#!/usr/bin/env python3
"""cot_truncate — roadmap P3 (post-audit deterministic version).

Fixes vs v1:
  - Explicit deterministic greedy flags: temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, seed=0, cache_prompt=False
  - Stops checking for draft cuts once </think> has been emitted (fixes post-</think> cutN bug)
  - Caps continuation tokens to max(256, max_tokens - n1) so total budget matches full arm
  - Measures think_tokens consistently as SSE token count before </think> across all arms
  - Logs did_cut (bool) and stop_reason on every record, and uses fixed gen_and_label.he_program()
"""
import argparse, json, os, re, sys, time, urllib.request

sys.path.insert(0, os.path.expanduser("~/interruptus"))

FENCE_RE = re.compile(r"```(?:python)?\s*\n.*?\n```", re.S)

def stream_until(server, prompt, stop_after_draft, buffer_tokens, max_tokens):
    req = urllib.request.Request(server + "/completion",
        json.dumps({"prompt": prompt, "temperature": 0.0, "top_k": 1,
                    "top_p": 1.0, "min_p": 0.0, "seed": 0,
                    "n_predict": max_tokens, "cache_prompt": False,
                    "stream": True}).encode(),
        {"Content-Type": "application/json"})
    text, n, cut, draft_at, think_end_n = "", 0, False, None, None
    stop_reason = "unknown"
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            raw = raw.strip()
            if not raw or not raw.startswith(b"data: "):
                continue
            d = json.loads(raw[6:])
            tok = d.get("content", "")
            text += tok
            n += 1
            if think_end_n is None and "</think>" in text:
                think_end_n = n
            if d.get("stop"):
                stop_reason = "limit" if d.get("stopped_limit") else str(d.get("stop_type", "eos"))
                break
            if stop_after_draft and think_end_n is None:
                if draft_at is None and FENCE_RE.search(text):
                    draft_at = n
                if draft_at is not None and n >= draft_at + buffer_tokens:
                    cut = True
                    stop_reason = "cut"
                    break
    return text, n, (think_end_n if think_end_n is not None else n), cut, stop_reason

def truncated_answer(server, prompt, partial_think, rem_tokens):
    forced = prompt + partial_think + "\n</think>\n\n"
    req = urllib.request.Request(server + "/completion",
        json.dumps({"prompt": forced, "temperature": 0.0, "top_k": 1,
                    "top_p": 1.0, "min_p": 0.0, "seed": 0,
                    "n_predict": max(256, rem_tokens), "cache_prompt": False}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    n2 = (d.get("usage") or {}).get("completion_tokens") or d.get("tokens_predicted", 0)
    sr = "limit" if d.get("stopped_limit") else str(d.get("stop_type", "eos"))
    return d.get("content", ""), int(n2), sr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8090")
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--buffer", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--arms", default="full,cut0,cutN")
    ap.add_argument("--out", default=os.path.expanduser("~/interruptus/work/p3_results_clean.jsonl"))
    args = ap.parse_args()

    import gen_and_label as G
    tasks = G.humaneval_tasks()[:args.tasks]
    done = set()
    if os.path.exists(args.out):
        done = {(json.loads(l)["task"], json.loads(l)["arm"]) for l in open(args.out)}
    out = open(args.out, "a")

    for t in tasks:
        tid = t["task_id"].replace("/", "_")
        msgs = G.he_messages(t)
        prompt = json.loads(urllib.request.urlopen(urllib.request.Request(
            args.server + "/apply-template",
            json.dumps({"messages": msgs}).encode(),
            {"Content-Type": "application/json"}), timeout=120).read())["prompt"]

        for arm in args.arms.split(","):
            if (tid, arm) in done:
                continue
            t0 = time.time()
            if arm == "full":
                text, n, think_tok, cut, sr = stream_until(args.server, prompt, False, 0, args.max_tokens)
                total_tok = n
                final = text.split("</think>")[-1] if "</think>" in text else ""
            else:
                buf = 0 if arm == "cut0" else args.buffer
                partial, n1, think_tok, cut, sr = stream_until(args.server, prompt, True, buf, args.max_tokens)
                if cut:
                    final, n2, sr2 = truncated_answer(args.server, prompt, partial, args.max_tokens - n1)
                    total_tok, sr = n1 + n2, f"cut->{sr2}"
                else:
                    total_tok = n1
                    final = partial.split("</think>")[-1] if "</think>" in partial else ""
            code, unclosed = G.extract_code(final) if final.strip() else ("", False)
            rc, _err = G.run_sandboxed(G.he_program(t, code)) if code.strip() else (1, "EMPTY")
            rec = {"task": tid, "arm": arm, "pass": int(rc == 0), "did_cut": bool(cut),
                   "stop_reason": sr, "total_tokens": total_tok, "think_tokens": think_tok,
                   "wall_s": int(time.time() - t0)}
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(rec, flush=True)

if __name__ == "__main__":
    main()
