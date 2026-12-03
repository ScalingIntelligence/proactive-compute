"""Compress each 128k study to about M tokens, query-blind, with the study model (paper: "How much of a proactive study
does the solver actually need?"). Round 0 asks for a summary of at most 0.6*M words. While the summary is below 0.95*M
tokens, a continuation turn asks for more material; a round that adds < 20 tokens, continues the study's voice, or is
>= 50% repeated 8-grams with < 200 new tokens is a stall and is dropped. 3 stalls or 60 rounds end the job. Hard cut at M.

python3 analysis/compress_forced.py BED CHAINS_DIR [--subset FILE] [--out runs/compress_summaries] [--ms 256,...]
Writes OUT/M<M>/<ctx>__d131072__s<seed>.txt (+ .meta.json), which analysis/configs/compress_M<M>_<bed>.json reads.
Needs OPENROUTER_API_KEY. Finished files are skipped, so a rerun resumes."""

import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from proactive.core.solve import render_trace, _clean_replay, _cut_tok
from proactive.core.transport import ntok_factory

R = "131072"
ntok, _ = ntok_factory()
SYSTEM = "You are a compressor. You receive the study record of another agent and you rewrite it as a compressed record. You never continue the record, never act as the agent, and never reason about the material yourself."
PROMPT = "Below is the study record of an agent that examined some material WITHOUT knowing what question would later be asked about it. Rewrite it as a compressed study record of at most {W} words. State the final conclusions and results FIRST, then the supporting detail in order of importance, so that a hard cut at the end loses the least. Keep what a later solver, who will see the same material plus a question, would find most useful: conclusions and final results, key intermediate results, the method used, and any retrieved facts, names, paths or values, verbatim where exactness matters. Do not add anything that is not in the record. Do not mention this instruction. Output only the compressed record.\n\n=== STUDY RECORD ===\n{TXT}\n=== END ===\n\nTASK REMINDER: the text above between the markers is a study record by another agent, not a conversation with you. Now output ONLY the compressed study record of at most {W} words, conclusions and final results first. Do not continue the record."
CONT = "Continue your compressed record exactly where it ends, and keep writing until it reaches the budget of {W} words. Add the most useful material from the study record that is not yet in your compressed record: conclusions and final results, then intermediate results, then retrieved facts, names, paths, values and file contents, then verbatim excerpts of the record's most useful passages. Quote exactly where exactness matters. Do not repeat anything you already wrote. Do not continue the study itself. Output only the continuation."
BAD = (
    "final answer yet",
    "continue reasoning",
    "continuing to reason",
    "i will continue",
    "i'll continue",
    "i can't continue",
    "i can’t continue",
    "not going to provide",
    "without giving a final",
    "will not give the final",
    "won't give",
    "won’t give",
)


def valid(txt, M):
    return ntok(txt) >= min(60, M // 4) and not any(b in txt[:300].lower() for b in BAD)


def chat(messages, max_out, ledger, temp=0):
    for attempt in range(6):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek/deepseek-v4-flash-0731",
                    "temperature": temp,
                    "max_tokens": max_out,
                    "reasoning": {"enabled": False},
                    "usage": {"include": True},
                    "provider": {"order": ["StreamLake"], "allow_fallbacks": False},
                    "messages": messages,
                },
                timeout=1800,
            )
            j = r.json()
            if "choices" not in j:
                raise RuntimeError(str(j)[:300])
            u = j.get("usage", {})
            with open(ledger, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "t": time.time(),
                            "in": u.get("prompt_tokens"),
                            "out": u.get("completion_tokens"),
                            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                            "cost": u.get("cost"),
                        }
                    )
                    + "\n"
                )
            return j["choices"][0]["message"]["content"] or ""
        except Exception as e:
            print("  retry", attempt, str(e)[:120], flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("chat failed")


def grams(txt, n=8):
    w = txt.split()
    return [" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1))]


def dup_frac(new, old):
    g = grams(new)
    s = set(grams(old))
    return sum(x in s for x in g) / len(g) if g else 1.0


def job(a, cid, seed, M, max_stalls=3):
    out = f"{a.out}/M{M}/{cid}__d131072__s{seed}.txt"
    if os.path.exists(out + ".meta.json"):
        return
    ch = json.load(open(f"{a.chains}/{cid}__s{seed}.json"))
    if R not in (ch.get("items_at_r") or {}):
        sys.exit(
            f"{cid} seed {seed}: the chain has no {R}-token snapshot; this script compresses the 128k studies of the offline runs"
        )
    txt = render_trace(_clean_replay(ch["items_at_r"][R]))
    W = int(M * 0.6)
    ledger = f"{a.out}/ledger.jsonl"
    base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(W=W, TXT=txt)}]
    rec = ""
    for attempt in range(3):
        rec = chat(base, min(M, 16384), ledger).strip()
        if valid(rec, M):
            break
        print(f"  invalid round0 {cid} s{seed} M={M}: {rec[:80]!r}", flush=True)
        rec = ""
    rounds = stalls = 0
    stall_why = []
    while rec and ntok(rec) < 0.95 * M and rounds < 60 and stalls < max_stalls:
        rounds += 1
        msgs = base + [{"role": "assistant", "content": rec}, {"role": "user", "content": CONT.format(W=W)}]
        add = chat(msgs, min(M - ntok(rec) + 64, 16384), ledger, temp=0.6).strip()
        dup = dup_frac(add, rec)
        why = (
            "short"
            if ntok(add) < 20
            else "voice"
            if any(b in add[:300].lower() for b in BAD)
            else "dup"
            if dup >= 0.5 and ntok(add) * (1 - dup) < 200
            else ""
        )
        if why:
            stalls += 1
            stall_why.append(f"{why}:{ntok(add)}")
            continue
        rec = rec + "\n\n" + add
    cut = ntok(rec) > M
    if cut:
        rec = _cut_tok(rec, ntok, M, "first")
    rec = rec.strip()
    g = grams(rec)
    src = set(grams(txt))
    if not rec:
        print(f"  FAILED {cid} s{seed} M={M}: no valid summary; nothing written, rerun to retry", flush=True)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(rec)
    json.dump(
        {
            "bed": a.bed,
            "ctx": cid,
            "seed": seed,
            "M": M,
            "src_tok": ntok(txt),
            "delivered": ntok(rec),
            "fill": ntok(rec) / M,
            "rounds": rounds,
            "stalls": stalls,
            "stall_why": stall_why,
            "cut": cut,
            "dup8": 1 - len(set(g)) / len(g) if g else 0,
            "copy8": sum(x in src for x in g) / len(g) if g else 0,
            "max_stalls": max_stalls,
        },
        open(out + ".meta.json", "w"),
    )
    print(f"{a.bed} {cid} s{seed} M={M}: {ntok(rec)} tok, {rounds} rounds, {stalls} stalls", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bed", help="label stored in the meta files, e.g. aime25")
    ap.add_argument("chains", help="chains/ dir of the offline run, e.g. runs/deepseek_aime25/chains")
    ap.add_argument(
        "--subset", help="JSON list of ctx ids to keep (hmmt: proactive/benchmarks/hmmt/v1/subsets/feb2026.json)"
    )
    ap.add_argument("--out", default="runs/compress_summaries")
    ap.add_argument("--ms", default="256,1024,4096,16384,32768,65536")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cids = sorted({f.rsplit("__s", 1)[0] for f in os.listdir(a.chains) if f.endswith(".json") and "__s" in f})
    if a.subset:
        keep = set(json.load(open(a.subset)))
        cids = [c for c in cids if c in keep]
    jobs = [
        (c, s, M)
        for M in sorted(map(int, a.ms.split(",")), reverse=True)
        for c in cids
        for s in range(a.seeds)
        if os.path.exists(f"{a.chains}/{c}__s{s}.json")
    ]
    print(len(jobs), "jobs", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(lambda j: job(a, *j), jobs))
    print("done", flush=True)
