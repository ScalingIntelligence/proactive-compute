"""GLM-5.3-flash grading of the judged benchmarks (SWE-QA-Pro, StudyBench, Harvey LAB), as in the paper runs.
python3 offline/grade_glm.py 'runs/<run>/cells/*.json' --out runs/<run>/judge_glm.jsonl --hosted   (OpenRouter, Z.AI)
python3 offline/grade_glm.py ... --base http://<glm host>:8100                                    (self-hosted vLLM)
The last row per cell_id in --out is the grade; error rows are retried on the next pass."""

import argparse, glob, json, os, random, sys, types, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from concurrent.futures import ThreadPoolExecutor, as_completed
from proactive.beds import make_bed
from proactive.beds.harvey import ROOT, single_judge_prompt, parse_single_verdicts
from proactive.core.transport import Ledger
from proactive.core.transport_chat import ChatCompletions

ap = argparse.ArgumentParser()
ap.add_argument("answers", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="z-ai/glm-5.3-flash")
ap.add_argument("--base", default=os.environ.get("GLM_BASE", ""))
ap.add_argument("--hosted", action="store_true")
ap.add_argument("--provider", default="Z.AI")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--limit", type=int)
ap.add_argument(
    "--done-from", nargs="*", default=[], help="also skip cells judged without error in these judge files (globs)"
)
a = ap.parse_args()


def load(p):
    try:
        return [json.load(open(p))]
    except Exception:
        return []


rows = [
    r
    for f in a.answers
    for p in glob.glob(f)
    for r in load(p)
    if r.get("bed") in ("sweqa_pro", "studybench", "harvey") and r.get("ok") and not r.get("error")
]
# only rows without `error` count as done, so a failed judge call is retried on the next pass
# (the last row per cell_id is the grade)
done = {o["cell_id"] for o in map(json.loads, open(a.out)) if not o.get("error")} if os.path.exists(a.out) else set()
for g in a.done_from:
    for p in glob.glob(g):
        if os.path.abspath(p) != os.path.abspath(a.out):
            for l in open(p):
                try:
                    o = json.loads(l)
                    if not o.get("error"):
                        done.add(o["cell_id"])
                except Exception:
                    pass
rows = [r for r in rows if r["cell_id"] not in done]
if a.limit:
    rows = random.Random(0).sample(rows, min(a.limit, len(rows)))
led = Ledger(a.out + ".calls.jsonl", max_out_tok=10**12)
if not a.hosted and not a.base:
    raise SystemExit(
        "set --base http://<glm node>:8100 (or GLM_BASE) for the self-hosted judge, or --hosted for OpenRouter"
    )
if a.hosted:
    tp = ChatCompletions({"kind": "openrouter", "model": a.model, "timeout_s": 900, "provider": a.provider or None})
    URL, HDR = (
        "https://openrouter.ai/api/v1/chat/completions",
        {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
    )
else:
    tp = ChatCompletions({"kind": "vllm", "model": a.model, "base": a.base, "timeout_s": 900})
    URL, HDR = a.base.rstrip("/") + "/v1/chat/completions", {"Content-Type": "application/json"}
beds, items = {}, {}
for name in ("sweqa_pro", "studybench_dspy", "studybench_openclaw"):
    cfg = json.load(open(f"offline/configs/deepseek_{name}.json"))
    try:
        bed = make_bed(cfg["bed"], dict(cfg["bed_cfg"]))
    except (SystemExit, Exception) as e:  # corpus not cloned: its cells become error rows
        print(f"skipping {name}: {e}", file=sys.stderr)
        continue
    bed.run = types.SimpleNamespace(core_gate=bool(cfg.get("core_gate", True)), transport=tp)
    bed.judge_ledger = led
    for it in bed.items(10**6, 10**6, random.Random(0)):
        beds[it["ctx_id"], it["q_id"]] = bed
        items[it["ctx_id"], it["q_id"]] = it
crit = {
    t["id"]: t["criteria"]
    for t in (json.load(open(p)) for p in glob.glob(os.path.join(ROOT, "tasks", "*", "task.json")))
}


def harvey(r):
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": single_judge_prompt(r["question"], r["pred"], crit[r["q_id"]])}],
        "max_tokens": int(16000 * float(os.environ.get("JUDGE_TOK_SCALE", 1))),
    }
    if a.hosted:
        body["reasoning"] = {"effort": "medium"}
    if a.hosted and a.provider:
        body["provider"] = {"order": [a.provider], "allow_fallbacks": False}
    v = None
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), HDR)
            text = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
            v = parse_single_verdicts(text, crit[r["q_id"]])
        except Exception:
            v = None
        if v:
            break
    if not v:
        raise RuntimeError("no verdicts")
    n = len(v) or 1
    return sum(1 for x in v.values() if x["pass"]) / n, json.dumps({"criteria": v, "judge_mode": "single"})


def one(r):
    out = {
        "cell_id": r["cell_id"],
        "bed": r["bed"],
        "judge": a.model,
        "provider": a.provider if a.hosted else "self-hosted " + a.base,
    }
    try:
        if r["bed"] == "harvey":
            out["correct"], out["grade_detail"] = harvey(r)
        else:
            k = (r["ctx_id"], r["q_id"])
            c, d = beds[k].grade(r["answer_payload"], items[k])
            out["correct"], out["grade_detail"] = float(c), d
    except Exception as e:
        out["correct"], out["error"] = None, repr(e)[:300]
    return out


n = bad = 0
with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
    for fu in as_completed([ex.submit(one, r) for r in rows]):
        o = fu.result()
        f.write(json.dumps(o) + "\n")
        f.flush()
        n += 1
        bad += o["correct"] is None
print(f"judged {n} cells ({bad} errors) -> {a.out}; ledger {json.dumps(led.status())}")
