from __future__ import annotations
import json
import os
import re
from .. import prompts
from . import budget

ANSWER_RESERVE_SLACK = 512


def _cell_tag(kind, bed, item, arm, t_budget, seed):
    return f"{kind}:{bed.name}:{arm}:t{t_budget}:{item.get('ctx_id')}:{item.get('q_id')}:s{seed}"


def think_fresh(bed, item, user, t_budget, run, ledger, arm, seed=0, prefix_items=None):
    tool = bed.tools() if bed.solver_tool else None
    h = tool.open(item["ctx_id"], arm) if tool else None
    st = budget.new_chain(
        system=bed.think_system,
        tool_schema=tool.schema if tool else None,
        tool_exec=(lambda name, args: tool.call(h, name, args)) if tool else None,
        transport=run.transport,
        ledger=ledger,
        tag=_cell_tag("think", bed, item, arm, t_budget, seed),
        cap=budget.call_cap(t_budget) * run.call_cap_mult(bed),
    )
    st["tail"] = run.reflect_tail_tok
    st["reserve"] = run.answer_tok(bed) + ANSWER_RESERVE_SLACK
    if getattr(run, "natural_stop", False):
        st["natural"] = True
        st["cap"] = 1 if not tool else st["cap"]
    if tool:
        st["out_cap"] = tool.out_cap
        if run.budget_mode == "total":
            st["tool_ntok"] = getattr(run.transport, "count_tokens", None) or run.ntok
    st["items"] = list(prefix_items or []) + [{"role": "user", "content": user}]
    try:
        return budget.spend_to(st, t_budget)
    finally:
        if tool:
            tool.close(h)


def trace_memory(run, item, arm, seed):
    if arm.startswith("p"):
        r_tok, k = arm[1:].split("x")
        parts = [_chain_prefix_text(run, item, r_tok, s) for s in range(int(k))]
        return "\n\n".join((f"=== independent study {i + 1} of {k} ===\n\n{p}" for i, p in enumerate(parts)))
    txt = _chain_prefix_text(run, item, arm[1:], seed, drop_results=_has_kind(run.memory_transform, "notes_only"))
    if run.memory_transform:
        txt = transform_memory(txt, run.memory_transform, item, run.ntok, run=run, arm=arm, seed=seed)
    return txt


def _has_kind(spec, kind):
    if not spec:
        return False
    if spec.get("kind") == "compose":
        return any((_has_kind(s, kind) for s in spec["specs"]))
    return spec.get("kind") == kind


def _chain_prefix_text(run, item, r_tok, seed, drop_results=False):
    ch = json.load(open(f"{run.outdir}/chains/{item['ctx_id']}__s{seed}.json"))
    prefix = (ch.get("items_at_r") or {}).get(str(r_tok))
    if prefix is None:
        raise RuntimeError(
            f"chain for {item['ctx_id']} s{seed} has no items_at_r[{r_tok}] -- rebuild chains with this direct arm"
        )
    if run.d_replay_trim:
        prefix = _clean_replay(prefix)
    if drop_results:
        # notes_only: drop the raw tool outputs and keep the study's own notes and queries
        prefix = [it for it in prefix if not (isinstance(it, dict) and it.get("type") == "function_call_output")]
    return render_trace(prefix)


def _cut_tok(txt, ntok, n, side):
    lo, hi = (0, len(txt))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        piece = txt[:mid] if side == "first" else txt[-mid:]
        if ntok(piece) <= n:
            lo = mid
        else:
            hi = mid - 1
    return txt[:lo] if side == "first" else txt[-lo:] if lo else ""


def gold_pattern(item):
    g = str(item.get("gold", item.get("answer", ""))).strip()
    if not g or len(g) > 12 or (not re.fullmatch("-?[\\w./\\\\{}]+", g)):
        return None
    return re.compile("(?<![\\w.])" + re.escape(g) + "(?![\\w])")


def _split_header(txt):
    hdr = prompts.TRACE_HEADER + "\n\n"
    return (hdr, txt[len(hdr) :]) if txt.startswith(hdr) else ("", txt)


_ATOMIC_SPAN = re.compile("```.*?```|\\\\\\[.*?\\\\\\]|\\\\\\(.*?\\\\\\)|\\$\\$.*?\\$\\$|\\$[^\\$\\n]+?\\$", re.S)
_SENT_SPLIT = re.compile("(?<=[.!?])\\s+|\\n+")


def _shuffle_units(body):
    units, pos = ([], 0)
    for m in _ATOMIC_SPAN.finditer(body):
        if m.start() > pos:
            units += [s.strip() for s in _SENT_SPLIT.split(body[pos : m.start()]) if s.strip()]
        units.append(m.group(0))
        pos = m.end()
    if pos < len(body):
        units += [s.strip() for s in _SENT_SPLIT.split(body[pos:]) if s.strip()]
    return units


def transform_memory(txt, spec, item, ntok, run=None, arm=None, seed=None):
    kind = spec.get("kind")
    if kind == "compose":
        for sub in spec["specs"]:
            txt = transform_memory(txt, sub, item, ntok, run=run, arm=arm, seed=seed)
        return txt
    if kind == "notes_only":
        return txt
    if kind in ("obs_only", "reasoning_only"):
        hdr, body = _split_header(txt)
        blocks = [b for b in body.split("\n\n") if b.strip()]
        query_prefix = prompts.TRACE_QUERY.split("{")[0]
        is_result = lambda b: b.startswith(prompts.TRACE_RESULT)
        is_tool = lambda b: is_result(b) or b.startswith(query_prefix)
        if not any((is_tool(b) for b in blocks)):
            return txt
        keep = [b for b in blocks if is_result(b) == (kind == "obs_only")]
        return hdr + "\n\n".join(keep)
    if kind == "shuffle_sent":
        import random

        hdr, body = _split_header(txt)
        units = _shuffle_units(body)
        random.Random(spec.get("seed", 0)).shuffle(units)
        return hdr + "\n".join(units)
    if kind == "reverse":
        hdr, body = _split_header(txt)
        paras = [p for p in body.split("\n\n") if p.strip()]
        return hdr + "\n\n".join(reversed(paras))
    if kind in ("numbers_only", "prose_only"):
        hdr, body = _split_header(txt)
        want_digit = kind == "numbers_only"
        lines = [l for l in body.split("\n") if bool(re.search("\\d", l)) == want_digit]
        return hdr + "\n".join(lines)
    if kind == "digits_x":
        hdr, body = _split_header(txt)
        return hdr + re.sub("\\d+(?:\\.\\d+)?", "X", body)
    if kind == "numbers_x":
        hdr, body = _split_header(txt)
        out = re.sub("(?<![\\w.])(?:\\d{2,}|\\d+\\.\\d+)(?![\\w])", "X", body)
        return hdr + out
    if kind in ("foreign", "foreign_scramble"):
        if run is None or arm is None or seed is None:
            raise ValueError(f"memory_transform {kind!r} needs run/arm/seed")
        r_tok = arm[1:]
        chains_dir = f"{run.outdir}/chains"
        suffix = f"__s{seed}.json"
        ctx_ids = sorted((f[: -len(suffix)] for f in os.listdir(chains_dir) if f.endswith(suffix)))
        if item["ctx_id"] not in ctx_ids or len(ctx_ids) < 2:
            raise ValueError(
                f"memory_transform foreign: no sibling chain for {item['ctx_id']!r} s{seed} in {chains_dir}"
            )
        i = ctx_ids.index(item["ctx_id"])
        sibling = ctx_ids[(i + 1) % len(ctx_ids)]
        out = _chain_prefix_text(run, {"ctx_id": sibling}, r_tok, seed)
        if kind == "foreign_scramble":
            out = transform_memory(out, {"kind": "scramble", "seed": spec.get("seed", 0)}, item, ntok)
        return out
    if kind == "file":
        pq = f"{spec['dir']}/{item['ctx_id']}__{item['q_id']}__{arm}__s{seed}.txt"
        p0 = f"{spec['dir']}/{item['ctx_id']}__{item['q_id']}__{arm}.txt"
        p1 = f"{spec['dir']}/{item['ctx_id']}__{arm}__s{seed}.txt"
        p2 = f"{spec['dir']}/{item['ctx_id']}__{arm}.txt"
        p = next((x for x in (pq, p0, p1) if os.path.exists(x)), p2)
        if not os.path.exists(p):
            raise FileNotFoundError(f"memory_transform file: no artifact at {pq}, {p0}, {p1} or {p2}")
        hdr = "" if spec.get("no_header") else prompts.TRACE_HEADER + "\n\n"
        return hdr + open(p).read().strip()
    if kind == "window":
        hdr = prompts.TRACE_HEADER + "\n\n"
        body = txt[len(hdr) :] if txt.startswith(hdr) else txt
        n, where = (int(spec["tok"]), spec.get("where", "first"))
        if ntok(body) <= n:
            return txt
        if where in ("first", "last"):
            cut = _cut_tok(body, ntok, n, where)
        else:
            total = ntok(body)
            head = _cut_tok(body, ntok, (total - n) // 2, "first")
            cut = _cut_tok(body[len(head) :], ntok, n, "first")
        return hdr + cut.strip() if txt.startswith(hdr) else cut.strip()
    if kind in ("redact", "corrupt"):
        pat = gold_pattern(item)
        if pat is None:
            return txt
        if kind == "redact":
            return pat.sub("[value omitted]", txt)
        g = str(item.get("gold", item.get("answer", ""))).strip()
        if not re.fullmatch("-?\\d+", g):
            return txt
        wrong = str((int(g) + int(spec.get("delta", 7))) % 1000)
        return pat.sub(wrong, txt)
    if kind in ("corrupt_derived", "corrupt_upstream"):
        hdr = prompts.TRACE_HEADER + "\n\n"
        body = txt[len(hdr) :] if txt.startswith(hdr) else txt
        num = re.compile("(?<![\\w.])(\\d+(?:\\.\\d+)?)(?![\\w])")
        given = set(num.findall(item.get("_context", "") or ""))

        def bump(tok):
            if "." in tok:
                a, b = tok.split(".")
                return f"{int(a) + 1}.{b}"
            return str(int(tok) + int(spec.get("delta", 7)))

        if kind == "corrupt_derived":
            out = num.sub(
                lambda m: bump(m.group(1)) if m.group(1) not in given and len(m.group(1)) > 1 else m.group(1), body
            )
        else:
            first = next(
                (m.group(1) for m in num.finditer(body) if m.group(1) not in given and len(m.group(1)) > 1), None
            )
            out = body if first is None else re.sub("(?<![\\w.])" + re.escape(first) + "(?![\\w])", bump(first), body)
        return hdr + out if txt.startswith(hdr) else out
    if kind == "corrupt_tail":
        hdr, body = _split_header(txt)
        n = int(spec.get("tok", 1024))
        delta = int(spec.get("delta", 1))
        tail = _cut_tok(body, ntok, n, "last")
        head = body[: len(body) - len(tail)]
        bad = re.sub("\\d", lambda m: str((int(m.group(0)) + delta) % 10), tail)
        return hdr + head + bad
    if kind == "scramble":
        import random

        paras = [p for p in txt.split("\n\n") if p.strip()]
        random.Random(spec.get("seed", 0) + len(txt)).shuffle(paras)
        return "\n\n".join(paras)
    raise ValueError(f"unknown memory_transform kind {kind!r}")


def trace_replay_items(run, item, arm, seed):
    if not getattr(run, "d_replay_encrypted", True):
        return []
    if getattr(run.transport, "kind", "openai_responses") != "openai_responses":
        return []
    ch = json.load(open(f"{run.outdir}/chains/{item['ctx_id']}__s{seed}.json"))
    prefix = (ch.get("items_at_r") or {}).get(arm[1:]) or []
    return [
        it for it in prefix if isinstance(it, dict) and it.get("type") == "reasoning" and it.get("encrypted_content")
    ]


_CTRL = re.compile(
    "</?\\|?(?:tool_call|tool_response|function_call|function_results?)\\|?>|<\\|im_(?:start|end)\\|>|</?｜DSML｜[^>\\n]*(?:>|$)|<｜[^｜>\\n]{1,40}(?:｜>|$)|(?:\\bto=[\\w.]+)?<\\|(?:start|message|eom|end|channel|call|return|constrain)\\|>(?:assistant(?: to=[\\w.]+)?)?|</?atem:\\w+[^>\\n]*(?:>|$)"
)


def _scrub(txt):
    return _CTRL.sub(" ", txt).strip()


def is_tool_syntax_answer(pred):
    if not pred or "<" not in pred:
        return False
    tags = len(_CTRL.findall(pred)) + len(re.findall("</?(?:atem:)?(?:invoke|parameter|function_calls)\\b[^>]*>", pred))
    if tags < 2:
        return False
    rest = _CTRL.sub(" ", pred)
    rest = re.sub("</?(?:atem:)?(?:invoke|parameter|function_calls)\\b[^>]*>", " ", rest)
    rest = re.sub("\\s+", " ", rest).strip()
    return len(rest) < 200 and "\n" not in rest


def render_trace(items):
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        typ, role = (it.get("type"), it.get("role"))
        if role == "user":
            continue
        if typ == "reasoning":
            txt = it.get("_visible_reasoning") or it.get("summary") or ""
            if isinstance(txt, list):
                txt = "\n".join((str(x) for x in txt))
            txt = _scrub(str(txt))
            if txt:
                out.append(f"{prompts.TRACE_NOTE}\n{txt}")
        elif typ in ("function_call", "tool_call"):
            args = it.get("arguments") or it.get("args") or ""
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    args = parsed.get("query") if isinstance(parsed, dict) and "query" in parsed else args
                except Exception:
                    pass
            if not isinstance(args, str):
                args = json.dumps(args)
            label = prompts.TRACE_QUERY.format(name=it.get("name") or "tool")
            args = _scrub(args)
            if args:
                out.append(f"{label}\n{args}")
        elif typ == "function_call_output":
            res = it.get("output") or it.get("content") or ""
            if not isinstance(res, str):
                res = json.dumps(res)
            res = _scrub(res)
            if res:
                out.append(f"{prompts.TRACE_RESULT}\n{res}")
        elif role == "assistant" or typ == "message":
            txt = it.get("content") or ""
            if isinstance(txt, list):
                txt = "\n".join((p.get("text", "") for p in txt if isinstance(p, dict)))
            txt = _scrub(str(txt))
            if txt:
                out.append(f"{prompts.TRACE_NOTE}\n{txt}")
    if not out:
        return ""
    return prompts.TRACE_HEADER + "\n\n" + "\n\n".join(out)


def forced_answer(bed, st, t_budget, run, ledger, arm, item=None, seed=0):
    items = st["items"]
    if run.answer_backtrack:
        items = _sentence_backtrack(items)
    if run.answer_tags:
        items = _tag_traces(items)
    st["answer_items"] = items
    return run.transport.respond(
        input_items=items + [{"role": "user", "content": bed.answer_nudge}],
        instructions=bed.think_system,
        tools=None,
        effort=None,
        max_output_tokens=run.answer_tok(bed),
        ledger=ledger,
        trim=True,
        tag=_cell_tag("answer", bed, item, arm, t_budget, seed) if item else f"answer:{bed.name}:{arm}:t{t_budget}",
    )


def _clean_replay(prefix):
    import copy

    prefix = copy.deepcopy(prefix)
    while prefix:
        it = prefix[-1]
        dangling = bool(it.get("tool_calls")) or it.get("type") in ("function_call", "tool_call")
        if not dangling:
            break
        prefix.pop()
    return _sentence_backtrack(prefix) if prefix else prefix


def _sentence_backtrack(items):
    import copy

    items = copy.deepcopy(items)
    for it in reversed(items):
        key = (
            "_visible_reasoning"
            if it.get("type") == "reasoning"
            else "content"
            if it.get("type") == "message" or "role" in it
            else None
        )
        if not key:
            continue
        t = it.get(key)
        if isinstance(t, list):
            if not t or not t[-1].get("text", "").strip():
                continue
            cut = _last_sentence_end(t[-1]["text"])
            if cut:
                t[-1]["text"] = t[-1]["text"][:cut]
            break
        if isinstance(t, str) and t.strip():
            cut = _last_sentence_end(t)
            if cut:
                it[key] = t[:cut]
            break
    return items


def _tag_traces(items):
    import copy

    items = copy.deepcopy(items)
    for it in items:
        if not (
            it.get("type") == "reasoning"
            or (it.get("role") == "assistant" and it.get("type") in (None, "message") and (not it.get("tool_calls")))
        ):
            continue
        key = "_visible_reasoning" if it.get("type") == "reasoning" else "content"
        t = it.get(key)
        if isinstance(t, list):
            if t and t[-1].get("text", "").strip():
                t[0]["text"] = "<think_so_far>\n" + t[0]["text"]
                t[-1]["text"] += "\n</think_so_far>"
        elif isinstance(t, str) and t.strip():
            it[key] = f"<think_so_far>\n{t}\n</think_so_far>"
    return items


def _last_sentence_end(t):
    cut = max((t.rfind(x) for x in (". ", ".\n", "! ", "!\n", "? ", "?\n")))
    return cut + 1 if cut > len(t) // 2 else 0
