#!/usr/bin/env python3
# vecsperanto M3 cross-family (post-audit clean version).
# Fixes vs v1:
#   - Source probe `clf` trained STRICTLY on Model A's 499 MBPP runs (ZERO HumanEval overlap!)
#   - Explicitly prints confound baselines (-prompt_len, -gen_len, y_A agreement)
#   - Accepts --records-a and --records-g to evaluate clean n_predict=2048 labels
import os, json, glob, argparse, numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WORK=os.path.expanduser("~/interruptus/work")
DIV_A=os.path.join(WORK,"feats_div2_27b"); DIV_G=os.path.join(WORK,"feats_div2_gemma")
G_OWN=os.path.join(WORK,"feats_gemmaown"); G_MBPP=os.path.join(WORK,"feats_gemma_mbpp")
COD_A=os.path.join(WORK,"feats")
A_LAYERS=[24,25,26,27,28,29,30]; AL=28; DA=2048
GL=29; K=256; GATE_W=3

ap=argparse.ArgumentParser()
ap.add_argument("--records-a", default=os.path.join(WORK,"records.jsonl"))
ap.add_argument("--records-g", default=os.path.join(WORK,"records_gemma.jsonl"))
args=ap.parse_args()

mani=open(os.path.join(G_OWN,"manifest.tsv")).read().splitlines()
G_LAYERS=[int(x) for x in mani[1].split("\t")[3].split(",")]
DG=np.fromfile(glob.glob(os.path.join(G_OWN,"*.f32"))[0],dtype=np.float32).size//len(G_LAYERS)

def load(dirp,layers,L,ids,dim):
    off=layers.index(L)
    return np.stack([np.fromfile(os.path.join(dirp,i+".f32"),dtype=np.float32)[off*dim:(off+1)*dim] for i in ids])
def ids_in(d): return {f[:-4] for f in os.listdir(d) if f.endswith(".f32")}

div_ids=sorted(ids_in(DIV_A)&ids_in(DIV_G))
Ad=load(DIV_A,A_LAYERS,AL,div_ids,DA); Gd=load(DIV_G,G_LAYERS,GL,div_ids,DG)
amu,asd=Ad.mean(0),Ad.std(0)+1e-6; gmu,gsd=Gd.mean(0),Gd.std(0)+1e-6
pa=PCA(n_components=K,svd_solver="randomized",random_state=0).fit((Ad-amu)/asd)
pg=PCA(n_components=K,svd_solver="randomized",random_state=0).fit((Gd-gmu)/gsd)
Ak=pa.transform((Ad-amu)/asd); Gk=pg.transform((Gd-gmu)/gsd)

mb_ids=sorted(ids_in(G_MBPP)&ids_in(COD_A))
Amb=load(COD_A,A_LAYERS,AL,mb_ids,DA); Gmb=load(G_MBPP,G_LAYERS,GL,mb_ids,DG)
Amb_k=pa.transform((Amb-amu)/asd); Gmb_k=pg.transform((Gmb-gmu)/gsd)
print(f"anchors: prose={len(div_ids)}  mbpp-pairs={len(mb_ids)}")

# Load A records & build strictly disjoint MBPP-only training set
rec_a={r["id"]:r for r in (json.loads(l) for l in open(args.records_a))}
mb_train_ids=sorted(ids_in(COD_A) & {k for k in rec_a if k.startswith("mbpp")})
Am_tr=pa.transform((load(COD_A,A_LAYERS,AL,mb_train_ids,DA)-amu)/asd)
ym_tr=np.array([int(rec_a[i]["label"]) for i in mb_train_ids])
scA=StandardScaler().fit(Am_tr)
clf=LogisticRegression(C=0.01,max_iter=2000).fit(scA.transform(Am_tr),ym_tr)
print(f"source probe (CLEAN MBPP-only): N={len(ym_tr)} pass={ym_tr.sum()} fail={(1-ym_tr).sum()}")

rec_g={r["id"]:r for r in (json.loads(l) for l in open(args.records_g))}
he_ids=sorted(ids_in(G_OWN) & {k for k in rec_g if k.startswith("HumanEval")})
y_G=np.array([int(rec_g[i]["label"]) for i in he_ids])
plen_G=np.array([len(rec_g[i].get("prompt_str","")) for i in he_ids],dtype=float)
glen_G=np.array([float(rec_g[i].get("gen_len",0)) for i in he_ids],dtype=float)
Go=load(G_OWN,G_LAYERS,GL,he_ids,DG)
Gk_own=pg.transform((Go-gmu)/gsd)
print(f"eval: {len(he_ids)} HumanEval runs, pass={y_G.sum()} fail={(1-y_G).sum()}")
print(f"confound baselines: AUC(-prompt_len)={roc_auc_score(y_G,-plen_G):.4f}  AUC(-gen_len)={roc_auc_score(y_G,-glen_G):.4f}")
if all(i in rec_a for i in he_ids):
    y_A_he=np.array([int(rec_a[i]["label"]) for i in he_ids])
    print(f"label-overlap ref : AUC(y_A->y_G)={roc_auc_score(y_G,y_A_he):.4f}  agree={(y_A_he==y_G).mean():.3f}\n")

def m3(w,tag,gate=False):
    if w==0:   Gt,At=Gk,Ak
    elif w<0:  Gt,At=Gmb_k,Amb_k
    else:      Gt=np.vstack([Gk]+[Gmb_k]*w); At=np.vstack([Ak]+[Amb_k]*w)
    R,_=orthogonal_procrustes(Gt,At)
    scores=clf.decision_function(scA.transform(Gk_own@R))
    auc=roc_auc_score(y_G,scores)
    mark=" <== CLEAN GATE" if gate else ""
    print(f"{tag:>24}: M3-transfer = {auc:.4f}{mark}")
    return auc

m3(0,"prose-only (Referenz)")
m3(1,"prose + mbpp x1")
auc_gate=m3(GATE_W,f"prose + mbpp x{GATE_W}",gate=True)
m3(10,"prose + mbpp x10")
m3(-1,"mbpp-only")
print(f"\nCLEAN M3 GATE (>0.80, MBPP-only clf, prose+mbpp x{GATE_W}): {'PASS' if auc_gate>0.80 else 'FAIL'}")
