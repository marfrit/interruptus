#!/usr/bin/env python3
# interruptus M1 phase 2/3: generation + labeling driver (post-audit clean version).
# Fixes vs v1:
#   - default n_predict=2048 (was 384, which caused unclosed-fence SyntaxError truncation)
#   - strict greedy flags: temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, seed=0
#   - he_program() always preserves imports & helper functions from t["prompt"]
#     (e.g. encode_cyclic in HumanEval_38, poly in HumanEval_32, encode_shift in HumanEval_50)
#   - records full stop metadata (truncated, tokens_predicted, unclosed_fence, stderr_tail)
#   - CLI flags --server, --model-id, --template-version, --n-predict, --ids-file, --stop

import json, os, sys, hashlib, subprocess, tempfile, urllib.request, argparse, re, time, ast

SERVER = "http://localhost:8085"
MODEL_ID = "qwen3.6-coding"
TEMPLATE_VERSION = "qwen3.6-jinja-enable_thinking_false"
N_PREDICT = 2048
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>"]
DATA = os.path.expanduser("~/interruptus/data")
WORK = os.path.expanduser("~/interruptus/work")
os.makedirs(WORK, exist_ok=True)

def post(path, payload, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def apply_template(messages):
    r = post("/apply-template", {"messages": messages})
    return r["prompt"]

def generate(prompt_str):
    r = post("/completion", {
        "prompt": prompt_str,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "n_predict": N_PREDICT,
        "cache_prompt": False,
        "stop": STOP_TOKENS,
        "seed": 0,
    })
    return (
        r.get("content", ""),
        bool(r.get("stopped_limit", False)),
        int(r.get("tokens_predicted", 0) or 0),
        str(r.get("stop_type", "")),
    )

CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
OPEN_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL)

def extract_code(text):
    m = CODE_FENCE.findall(text)
    if m:
        return max(m, key=len), False
    m2 = OPEN_FENCE.search(text)
    if m2:
        return m2.group(1), True  # unclosed fence (e.g. truncated)
    return text, False

BWRAP = ["bwrap",
    "--ro-bind", "/usr", "/usr",
    "--ro-bind", "/etc", "/etc",
    "--symlink", "usr/lib", "/lib",
    "--symlink", "usr/lib", "/lib64",
    "--symlink", "usr/bin", "/bin",
    "--symlink", "usr/sbin", "/sbin",
    "--tmpfs", "/home", "--tmpfs", "/root", "--tmpfs", "/tmp",
    "--proc", "/proc", "--dev", "/dev",
    "--chdir", "/sandbox",
    "--unshare-all", "--die-with-parent",
    "--ro-bind", "PROGPATH", "/sandbox/prog.py"]

def run_sandboxed(program_src, timeout=12):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program_src); progpath = f.name
    cmd = [x if x != "PROGPATH" else progpath for x in BWRAP] + ["/usr/bin/python3", "/sandbox/prog.py"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        rc = p.returncode
        err = p.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        rc, err = -9, "TIMEOUT"
    finally:
        os.unlink(progpath)
    return rc, err

def humaneval_tasks():
    return [json.loads(l) for l in open(os.path.join(DATA, "HumanEval.jsonl"))]

def mbpp_tasks():
    rows = [json.loads(l) for l in open(os.path.join(DATA, "mbpp.jsonl"))]
    return [r for r in rows if 11 <= r["task_id"] <= 510]

def he_messages(t):
    prompt = t["prompt"]
    user = ("Complete the following Python function. "
            "Reply with the complete function implementation in a single ```python code block, nothing else.\n\n"
            + prompt)
    return [{"role": "user", "content": user}]

def he_prompt_prefix(t):
    """Extract all imports and helper definitions preceding `def <entry_point>` in t["prompt"]."""
    prompt = t["prompt"]
    ep = t["entry_point"]
    m = re.search(rf"(?m)^def\s+{re.escape(ep)}\b", prompt)
    return prompt[:m.start()] if m else ""

def he_program(t, code):
    ep = t["entry_point"]
    if re.search(rf"(?m)^def\s+{re.escape(ep)}\b", code):
        # Always keep imports & helper functions (encode_cyclic, poly, encode_shift, typing, math...)
        prefix = he_prompt_prefix(t)
        full = prefix + "\n" + code if prefix.strip() else code
    else:
        full = t["prompt"] + "\n" + code
    return full + "\n" + t["test"] + "\ncheck(" + ep + ")\n"

def mbpp_messages(t):
    tests = "\n".join(t["test_list"])
    user = ("You are an expert Python programmer. Write a Python function for this task:\n"
            + t["text"] + "\n\nYour code must pass these tests:\n" + tests
            + "\n\nReply with only the function in a single ```python code block.")
    return [{"role": "user", "content": user}]

def mbpp_program(t, code):
    parts = [t.get("test_setup_code", "") or "", code]
    parts += t["test_list"]
    return "\n".join(parts) + "\n"

def main():
    global SERVER, MODEL_ID, TEMPLATE_VERSION, N_PREDICT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--family", choices=["humaneval","mbpp","both"], default="both")
    ap.add_argument("--tag", default="")
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--template-version", default=TEMPLATE_VERSION)
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    ap.add_argument("--ids-file", default="")
    args = ap.parse_args()
    SERVER, MODEL_ID, TEMPLATE_VERSION, N_PREDICT = args.server, args.model_id, args.template_version, args.n_predict

    rec_path = os.path.join(WORK, f"records{args.tag}.jsonl")
    done_ids = set()
    if os.path.exists(rec_path):
        for l in open(rec_path):
            try: done_ids.add(json.loads(l)["id"])
            except: pass

    allow_ids = None
    if args.ids_file:
        allow_ids = {l.strip() for l in open(args.ids_file) if l.strip()}

    tasks = []
    if args.family in ("humaneval","both"):
        for t in humaneval_tasks():
            tasks.append(("he", t["task_id"].replace("/","_"), t, he_messages, he_program))
    if args.family in ("mbpp","both"):
        for t in mbpp_tasks():
            tasks.append(("mbpp", f"mbpp_{t['task_id']}", t, mbpp_messages, mbpp_program))
    if allow_ids is not None:
        tasks = [x for x in tasks if x[1] in allow_ids]
    if args.limit:
        tasks = tasks[:args.limit]

    rec_f = open(rec_path, "a")
    npass = nfail = nskip = ntrunc = 0
    t0 = time.time()
    for i, (fam, tid, t, mk_msg, mk_prog) in enumerate(tasks):
        if tid in done_ids:
            nskip += 1; continue
        prompt_str = gen = None
        stopped_limit = False; tok_pred = 0; stop_type = ""
        for attempt in range(3):
            try:
                prompt_str = apply_template(mk_msg(t))
                gen, stopped_limit, tok_pred, stop_type = generate(prompt_str)
                break
            except Exception as e:
                print(f"[retry {attempt}] {tid}: {e}", flush=True)
                time.sleep(5)
        if gen is None:
            print(f"[ERR] {tid}: gave up after retries", flush=True); continue
        try:
            phash = hashlib.sha256(prompt_str.encode()).hexdigest()[:16]
            code, unclosed = extract_code(gen)
            program = mk_prog(t, code)
            rc, err = run_sandboxed(program)
            label = 1 if rc == 0 else 0
        except Exception as e:
            print(f"[ERR] {tid}: {e}", flush=True); continue

        rec = {
            "id": tid, "family": fam, "task_id": str(t.get("task_id")),
            "prompt_hash": phash, "model_id": MODEL_ID, "template_version": TEMPLATE_VERSION,
            "n_predict": N_PREDICT, "label": label, "rc": rc, "gen_len": len(gen),
            "tokens_predicted": tok_pred, "truncated": stopped_limit,
            "stop_type": stop_type, "unclosed_fence": unclosed,
            "stderr_tail": err, "prompt_str": prompt_str,
        }
        rec_f.write(json.dumps(rec) + "\n"); rec_f.flush()
        if label: npass += 1
        else: nfail += 1
        if stopped_limit: ntrunc += 1
        dt = time.time() - t0
        print(f"[{i+1}/{len(tasks)}] {tid} label={label} rc={rc} tok={tok_pred} trunc={int(stopped_limit)} "
              f"pass={npass} fail={nfail} ({dt/max(1,(npass+nfail)):.1f}s/task) err={err[:60]!r}", flush=True)

    rec_f.close()
    print(f"DONE pass={npass} fail={nfail} skip={nskip} trunc={ntrunc}", flush=True)

if __name__ == "__main__":
    main()
