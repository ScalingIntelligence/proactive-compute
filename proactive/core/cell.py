from __future__ import annotations
import json
import os
import re
import socket
import time
from . import budget, solve

CLAIM_STALE_S = 5400


def claim(run, item, arm, t_budget, seed):
    c = f"{run.outdir}/cells/{cell_id(item, arm, t_budget, seed)}.json.claim"
    os.makedirs(os.path.dirname(c), exist_ok=True)
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()}:{os.getpid()}".encode())
        os.close(fd)
        return c
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(c) > CLAIM_STALE_S or _owner_dead(c):
                os.utime(c, None)
                return c
        except OSError:
            pass
        return None


def _owner_dead(c):
    """True when the claim was written by a process on this machine that no longer runs (an interrupted run)."""
    host, _, pid = open(c).read().partition(":")
    if host != socket.gethostname() or not pid.isdigit():
        return False
    try:
        os.kill(int(pid), 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


_OK_RE = re.compile('"ok":\\s*(true|false)')


def is_done(run, item, arm, t_budget, seed):
    p = f"{run.outdir}/cells/{cell_id(item, arm, t_budget, seed)}.json"
    try:
        with open(p) as f:
            head = f.read(262144)
        m = _OK_RE.search(head)
        if m and m.group(1) == "true":
            return True
        return is_final(json.load(open(p)))
    except Exception:
        return False


def is_final(rec):
    return bool(rec.get("ok")) or any(
        (k in str(rec.get("error") or "") for k in ("maximum context length", "max_model_len"))
    )


def release(c):
    try:
        os.unlink(c)
    except OSError:
        pass


def cell_id(item, arm, t_budget, seed):
    return re.sub("[^A-Za-z0-9_.\\-]", "_", f"{item['ctx_id']}__{item['q_id']}__{arm}__t{t_budget}__s{seed}")


def shard_key(item, arm, t_budget, seed):
    if os.environ.get("SHARD_KEY") == "prefix":
        return f"{item['ctx_id']}__{item['q_id']}__{arm}__s{seed}"
    return cell_id(item, arm, t_budget, seed)


JUDGED = {"studybench", "sweqa_pro", "harvey"}


def run_cell(bed, item, arm, artifact, t_budget, seed, run, ledger):
    cid = cell_id(item, arm, t_budget, seed)
    path = f"{run.outdir}/cells/{cid}.json"
    if os.path.exists(path):
        cached = json.load(open(path))
        if is_final(cached):
            return cached
    is_direct = bool(re.fullmatch("d\\d+|p\\d+x\\d+", arm))
    prefix_items = []
    if is_direct:
        if run.memory_transform:
            item["_context"] = bed.context_text(item["ctx_id"])
        artifact = solve.trace_memory(run, item, arm, seed)
        prefix_items = solve.trace_replay_items(run, item, arm, seed)
    user = bed.user_turn(item, artifact)
    st = solve.think_fresh(bed, item, user, t_budget, run, ledger, arm, seed=seed, prefix_items=prefix_items)
    ans = solve.forced_answer(bed, st, t_budget, run, ledger, arm, item=item, seed=seed)
    raw = budget.query_log(st)
    from .. import prompts

    payload, tag_hit = prompts.extract_answer(ans["text"])
    if os.environ.get("DEFER_JUDGE") and bed.name in JUDGED:
        correct, detail = (None, json.dumps({"judge_deferred": True}))
    else:
        correct, detail = bed.grade(payload, item)
    rec = {
        "schema": 2,
        "runner": "proactive",
        "cell_id": cid,
        "bed": bed.name,
        "ctx_id": item["ctx_id"],
        "q_id": item["q_id"],
        "arm": arm,
        "test_budget": t_budget,
        "seed": seed,
        "correct": None if correct is None else float(correct),
        "grade_detail": str(detail),
        "pred": ans["text"] or "",
        "answer_payload": payload,
        "answer_tag_hit": tag_hit,
        "gold": str(item.get("gold")),
        "artifact_tok": run.ntok(artifact),
        "test_think_tok": st["spent"],
        "test_think_hidden": True,
        "budget_mode": run.budget_mode,
        "test_tool_tok": st.get("tool_tok", 0),
        "test_gen_tok": st["spent"] - st.get("tool_tok", 0),
        "dropped_calls": st["dropped"],
        "think_raw_tok": st["spent"],
        "answer_tok": ans["out_tok"],
        "think_rtok": st["rtok"],
        "answer_rtok": ans["rtok"],
        "think_segments": st["calls"],
        "tool_calls": len(st["tool_log"]),
        "in_toks": st.get("in_toks") or [],
        "in_tok_max": max([*(st.get("in_toks") or []), ans.get("in_tok") or 0], default=0),
        "answer_in_tok": ans.get("in_tok") or 0,
        "n_continuations": st["n_continuations"],
        "think_stalled": t_budget - st["spent"] >= budget.MIN_OUTPUT_TOK,
        "window_full": bool(st.get("window_full")),
        "window": ans.get("window"),
        "answer_prompt_tok": ans.get("prompt_tok"),
        "answer_max_tokens": ans.get("max_tokens"),
        "answer_capped_from": ans.get("capped_from"),
        "answer_trimmed_msgs": ans.get("trimmed_msgs") or 0,
        "answer_trimmed_tok": ans.get("trimmed_tok") or 0,
        "answer_finish": ans.get("finish_reason"),
        "ok": (bool(st["spent"]) or bool(st.get("window_full"))) and ans["ok"] and (st["err"] is None),
        "error": st["err"] or ans["error"],
        "atype": item.get("atype"),
        "category": item.get("category"),
        "asymmetric_construct": bool(bed.asymmetric),
        "question": str(item.get("question"))[:4000],
        "think_text": raw,
        "think_items": json.dumps(st["items"]),
        "answer_items": json.dumps(st.get("answer_items") or []),
        "answer_nudge": bed.answer_nudge,
        "memory_source": f"chains/{item['ctx_id']}__s{seed}.json#items_at_r[{arm[1:]}]" if is_direct else None,
        "memory_transform": run.memory_transform,
        "reflect_sees_query": getattr(run, "reflect_sees_query", False),
        "natural_stop": getattr(run, "natural_stop", False),
        "memory_replay_items": len(prefix_items),
        "memory_replay_bytes": sum((len(it.get("encrypted_content") or "") for it in prefix_items)),
        "tool_log": st["tool_log"],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2)
    os.replace(tmp, path)
    return rec


def failed_cell(run, it, arm, t, seed, exc):
    cid = cell_id(it, arm, t, seed)
    rec = {
        "schema": 2,
        "runner": "proactive",
        "cell_id": cid,
        "ctx_id": it["ctx_id"],
        "q_id": it["q_id"],
        "arm": arm,
        "test_budget": t,
        "seed": seed,
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
    }
    try:
        path = f"{run.outdir}/cells/{cid}.json"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            json.dump(rec, open(path, "w"), indent=2)
    except Exception:
        pass
    return rec
