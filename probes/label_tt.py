#!/usr/bin/env python3
# Label thinking:true runs in work/gate_gen/ (post-audit clean version).
# Fixes vs v1: unfinished capped runs (no </think>) are labeled 0 (fail),
# and fixed gen_and_label.he_program() preserves prompt helper functions.
import os, json, glob, sys
sys.path.insert(0, os.path.expanduser("~/interruptus"))
import gen_and_label as G

WORK = os.path.expanduser("~/interruptus/work")
GDIR = os.path.join(WORK, "gate_gen")
he_by = {t["task_id"].replace("/","_"): t for t in G.humaneval_tasks()}

out = open(os.path.join(WORK, "records_tt_clean.jsonl"), "w")
npass = nfail = nunfin = 0
for fp in sorted(glob.glob(os.path.join(GDIR, "*.gen.txt"))):
    tid = os.path.basename(fp)[:-8]
    text = open(fp).read()
    finished = "</think>" in text
    if not finished:
        rc, label, err = 1, 0, "UNFINISHED_CAP"
        nunfin += 1
    else:
        ans = text.split("</think>", 1)[1]
        code, _ = G.extract_code(ans)
        rc, err = G.run_sandboxed(G.he_program(he_by[tid], code)) if code.strip() else (1, "EMPTY")
        label = 1 if rc == 0 else 0
    if label: npass += 1
    else: nfail += 1
    rec = {"id": tid, "family": "he", "finished": finished, "rc": rc, "label": label, "err": err[:120]}
    out.write(json.dumps(rec) + "\n")
    print(f"{tid:14s} fin={str(finished):5s} label={label} rc={rc} err={err[:50]!r}")
out.close()
print(f"CLEAN TT LABELS: pass={npass} fail={nfail} unfinished={nunfin}")
