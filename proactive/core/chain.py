from __future__ import annotations
import json
import os
import threading
import time
from .. import prompts
from . import budget

_NEUTRAL_LK = threading.Lock()


def _dump_retry(obj, path, tries=60, wait=10):
    tmp = f"{path}.tmp{os.getpid()}"
    for k in range(tries):
        try:
            with open(tmp, "w") as f:
                json.dump(obj, f, indent=2)
            os.replace(tmp, path)
            return
        except OSError as e:
            print(
                f"  [chain] write of {os.path.basename(path)} failed ({e}); retry {k + 1}/{tries} in {wait}s",
                flush=True,
            )
            time.sleep(wait)
    raise OSError(f"could not write {path} after {tries} tries")


def cache(path, res, *, need):
    if not res.get("ok") or not res.get(need) or res.get("error"):
        return res
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _dump_retry(res, path)
    return res


def extract_memory(text):
    import re

    m = re.search("<memory>(.*?)</memory>", text or "", re.S)
    return (m.group(1) if m else text or "").strip()


def artifact_now(bed, st, cap, tag):
    d = st["tp"].respond(
        input_items=st["items"] + [{"role": "user", "content": bed.artifact_request(cap)}],
        tools=None,
        effort=None,
        max_output_tokens=cap or 4096,
        ledger=st["led"],
        tag=tag,
        trim=True,
    )
    return extract_memory(d["text"]) if d["ok"] else ""


def reflect_chain(bed, ctx_id, seed, run, ledger):
    path = f"{run.outdir}/chains/{ctx_id}__s{seed}.json"
    prior = None
    if os.path.exists(path):
        ch = json.load(open(path))
        old = int(ch.get("target_tok") or 0)
        if old >= run.max_r or not ch.get("ok"):
            return ch
        if getattr(run, "require_chains", False):
            raise SystemExit(
                f"study chain {path} has {old} tokens but this config needs {run.max_r} (require_chains: existing studies are reused, never extended)"
            )
        if str(old) not in (ch.get("items_at_r") or {}):
            return {
                "ok": False,
                "ctx_id": ctx_id,
                "seed": seed,
                "error": f"cannot extend chain {old}->{run.max_r}: no items_at_r[{old}] snapshot (r-arm-only chain)",
            }
        prior = ch
    elif getattr(run, "require_chains", False):
        raise SystemExit(
            f"missing study chain {path}: this config reuses existing studies (require_chains). Run the offline config first or link its chains/ folder into {run.outdir}/, see README. Remove require_chains to run new studies (costs API tokens)."
        )
    t0 = time.time()
    max_r = run.max_r
    tool = bed.tools()
    h = tool.open(ctx_id) if tool else None
    st = budget.new_chain(
        system=prompts.reflect_system(variant=run.reflect_variant),
        tool_schema=tool.schema if tool else None,
        tool_exec=(lambda name, args: tool.call(h, name, args)) if tool else None,
        transport=run.transport,
        ledger=ledger,
        tag=f"reflect:{ctx_id}:s{seed}",
        cap=budget.call_cap(max_r) * run.call_cap_mult(bed),
    )
    st["tail"] = run.reflect_tail_tok
    if run.r_arms:
        st["reserve"] = (getattr(run, "artifact_cap", None) or 4096) + 512
    if getattr(run, "continuations", None):
        st["nudges"] = list(run.continuations)
    else:
        st["nudges"] = list(prompts.STUDY_CONTINUATIONS)
    if tool:
        st["out_cap"] = int(run.bed_cfg.get("reflect_out_cap") or tool.out_cap)
    if prior:
        old = int(prior["target_tok"])
        st["items"] = json.loads(json.dumps(prior["items_at_r"][str(old)]))
        st["spent"] = int(prior["spent_at_r"][str(old)])
        st["rtok"] = int(prior.get("reasoning_tok") or 0)
        st["calls"] = int(prior.get("n_segments") or 0)
        st["n_continuations"] = int(prior.get("n_continuations") or 0)
        st["in_toks"] = list(prior.get("in_toks") or [])
        st["dropped"] = int(prior.get("dropped_calls") or 0)
        artifacts = dict(prior.get("artifacts") or {})
        per_arm = dict(prior.get("queries_at_r") or {})
        spent_at_r = dict(prior.get("spent_at_r") or {})
        items_at_r = dict(prior.get("items_at_r") or {})
        lo = old
    else:
        first = prompts.reflect_user(
            bed.context_text(ctx_id), bed.reflect_explore_for(run.prompt_variant) if tool else ""
        )
        if getattr(run, "reflect_sees_query", False):
            q = (getattr(run, "first_question", None) or {}).get(ctx_id)
            if not q:
                raise RuntimeError(f"reflect_sees_query: no question for {ctx_id}")
            first += (
                "\n\nOne question that will be asked about this material (others may be asked too):\n<question>\n"
                + q
                + "\n</question>"
            )
        st["items"] = [{"role": "user", "content": first}]
        artifacts, per_arm, spent_at_r, items_at_r = ({}, {}, {}, {})
        lo = 0
    r_set = {int(r) for r in run.r_arms if lo < int(r) <= max_r} | ({max_r} if run.r_arms else set())
    d_set = {int(r) for r in run.direct_arms if lo < int(r) <= max_r}
    try:
        return _checkpoints(
            bed,
            st,
            run,
            ctx_id,
            seed,
            max_r,
            r_set,
            d_set,
            artifacts,
            per_arm,
            spent_at_r,
            items_at_r,
            t0,
            path,
            prior=prior,
        )
    finally:
        if tool:
            tool.close(h)


def _checkpoints(
    bed, st, run, ctx_id, seed, max_r, r_set, d_set, artifacts, per_arm, spent_at_r, items_at_r, t0, path, prior=None
):
    def build(tgt):
        res = {
            "ok": bool(st["spent"]),
            "error": st["err"],
            "trace": budget.query_log(st),
            "trace_tok": st["spent"],
            "reasoning_tok": st["rtok"],
            "sql_tok": st["spent"] - st["rtok"],
            "n_segments": st["calls"],
            "stalled": tgt - st["spent"] >= budget.MIN_OUTPUT_TOK or st["err"] is not None,
            "window_full": bool(st.get("window_full")),
            "reflect_tool_calls": len(st["tool_log"]),
            "queries_at_r": per_arm,
            "n_continuations": st["n_continuations"],
            "in_toks": st.get("in_toks") or [],
            "dropped_calls": st["dropped"],
            "artifacts": artifacts,
            "spent_at_r": spent_at_r,
            "items_at_r": items_at_r,
            "ctx_id": ctx_id,
            "seed": seed,
            "target_tok": tgt,
            "wall_s": round(time.time() - t0, 1),
        }
        if prior:
            res["trace"] = "\n\n".join((x for x in (prior.get("trace"), res["trace"]) if x))
            res["reflect_tool_calls"] += int(prior.get("reflect_tool_calls") or 0)
            res["wall_s"] += float(prior.get("wall_s") or 0)
            res["extended_from"] = (prior.get("extended_from") or []) + [int(prior["target_tok"])]
            if not res["ok"] or res["error"]:
                res["_bad"] = True
        return res

    for target in sorted(r_set | d_set):
        budget.spend_to(st, target)
        guard = run.budget_guard_tok
        if guard and st["spent"] > target + guard:
            return {
                "ok": False,
                "ctx_id": ctx_id,
                "seed": seed,
                "error": f"budget violation: provider returned {st['spent']} tok against target {target}; chain discarded, rerun to redraw",
            }
        spent_at_r[str(target)] = st["spent"]
        if target in d_set:
            items_at_r[str(target)] = json.loads(json.dumps(st["items"]))
        if target in r_set:
            artifacts[str(target)] = artifact_now(
                bed, st, getattr(run, "artifact_cap", None), f"artifact:{ctx_id}:s{seed}:r{target}"
            )
            per_arm[str(target)] = len(st["tool_log"])
        if target in d_set and target < max_r and st["err"] is None:
            cache(path, build(target), need="trace_tok")
    res = build(max_r)
    if res.pop("_bad", False):
        return res
    return cache(path, res, need="trace_tok")


def neutral_block(seed, run, ledger, target_tok):
    path = f"{run.outdir}/artifacts/NEUTRAL__s{seed}.json"
    if os.path.exists(path):
        return json.load(open(path))
    with _NEUTRAL_LK:
        if os.path.exists(path):
            return json.load(open(path))
        return _neutral_generate(path, seed, run, ledger, target_tok)


def _neutral_generate(path, seed, run, ledger, target_tok):
    cap = int(target_tok * 1.3) + 64
    r = run.transport.chat(
        system=prompts.NEUTRAL_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"Write the advice block now. Target roughly {int(target_tok * 0.75)} words: keep adding further checks, pitfalls and procedural detail until you reach that length.",
            }
        ],
        max_tokens=cap,
        effort=None,
        ledger=ledger,
        tag="neutral",
    )
    art = extract_memory(r["text"])
    if not r["ok"] or not art.strip():
        raise RuntimeError(
            f"neutral block generation failed (ok={r['ok']}, error={r['error']}) -- refusing to cache; relaunch the run"
        )
    rec = {"seed": seed, "artifact": art, "ok": True, "error": None}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _dump_retry(rec, path)
    return rec
