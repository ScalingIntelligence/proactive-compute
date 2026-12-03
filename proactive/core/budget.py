from __future__ import annotations
import json
import math
from .. import prompts
from .transport_chat import is_window_error

MIN_OUTPUT_TOK = 16
REFLECT_TAIL_TOK = 128
CALLS_PER_TOKEN = 40
CALL_SLACK = 80
STALL_LIMIT = 3
TINY_SEG_TOK, TINY_SEG_LIMIT = (48, 8)


def call_cap(target_tok, floor=40):
    return max(floor, math.ceil(target_tok / CALLS_PER_TOKEN) + CALL_SLACK)


def new_chain(*, system, tool_schema, tool_exec, transport, ledger, tag, cap):
    return {
        "items": [],
        "system": system,
        "tool_schema": tool_schema,
        "tool_exec": tool_exec,
        "tp": transport,
        "led": ledger,
        "tag": tag,
        "cap": cap,
        "spent": 0,
        "rtok": 0,
        "calls": 0,
        "tool_tok": 0,
        "tool_log": [],
        "dropped": 0,
        "err": None,
        "stalls": 0,
        "n_continuations": 0,
        "in_toks": [],
    }


def spend_to(st, target):
    nudges = st.get("nudges") or prompts.CONTINUATIONS
    tail = st.get("tail", REFLECT_TAIL_TOK)
    while (
        target - st["spent"] >= MIN_OUTPUT_TOK
        and st["calls"] < st["cap"]
        and (st["err"] is None)
        and (not st.get("window_full"))
    ):
        left = target - st["spent"]
        d = st["tp"].respond(
            input_items=st["items"],
            instructions=st["system"],
            tools=st["tool_schema"] if st["tool_schema"] and left > tail else None,
            effort="max",
            max_output_tokens=left,
            ledger=st["led"],
            tag=st["tag"],
            reserve=st.get("reserve", 0),
        )
        st["calls"] += 1
        st["in_toks"].append(d.get("in_tok") or 0)
        if not d["ok"]:
            e = str(d["error"])
            if is_window_error(e) or ("http_413" in e and "exceeds the model" in e):
                # the served window (minus the answer reserve) is full: stop thinking here and answer
                st["window_full"] = True
                while st["items"] and st["items"][-1].get("type") in ("function_call", "function_call_output"):
                    st["items"].pop()
                break
            st["err"] = d["error"]
            break
        st["spent"] += d["out_tok"] or 0
        st["rtok"] += d["rtok"] or 0
        if not d["out_tok"] and (not d.get("in_tok")) and (d.get("incomplete") == "max_output_tokens"):
            break
        if not d["out_tok"]:
            st["stalls"] += 1
            if st["stalls"] >= STALL_LIMIT:
                st["err"] = "forcing_exhausted"
                break
            continue
        st["stalls"] = 0
        n_fc = sum((1 for i in d["output"] if i.get("type") == "function_call"))
        if (d["out_tok"] or 0) < TINY_SEG_TOK and (not n_fc):
            st["tiny"] = st.get("tiny", 0) + 1
            if st["tiny"] >= TINY_SEG_LIMIT:
                break
        else:
            st["tiny"] = 0
        keep = [i for i in d["output"] if i.get("type") != "function_call"]
        good = []
        for c in (i for i in d["output"] if i.get("type") == "function_call"):
            try:
                args = json.loads(c["arguments"])
            except (json.JSONDecodeError, TypeError):
                args = None
            if not isinstance(args, dict):
                st["dropped"] += 1
                continue
            keep.append(c)
            good.append((c, args))
        st["items"] += keep
        out_cap = st.get("out_cap") or 4000
        for c, args in good:
            name = c.get("name") or "tool"
            out = str(st["tool_exec"](name, args))
            if len(out) > out_cap:
                out = out[:out_cap].rsplit("\n", 1)[0] + "\n(tool output cut)"
            ntok = st.get("tool_ntok")
            if ntok:
                room = max(0, target - st["spent"])
                tt = ntok(out)
                if tt > room:
                    if room < 64:
                        out = "(tool output cut: budget)"
                    else:
                        n_keep = len(out)
                        while tt > room and n_keep > 0:
                            n_keep = int(n_keep * room / max(tt, 1) * 0.95)
                            out = out[:n_keep].rsplit("\n", 1)[0] + "\n(tool output cut: budget)"
                            tt = ntok(out)
                    tt = ntok(out)
                st["tool_tok"] += tt
                st["spent"] += tt
            st["items"].append(
                {"type": "function_call_output", "call_id": c.get("call_id") or f"call_{st['calls']}", "output": out}
            )
            q = (
                args["query"]
                if len(args) == 1 and "query" in args and isinstance(args["query"], str)
                else f"{name} {json.dumps(args, ensure_ascii=False)}"
            )
            st["tool_log"].append({"query": q, "result": out})
        if not good and d["status"] == "completed":
            if st.get("natural"):
                break
            st["items"].append({"role": "user", "content": nudges[st["n_continuations"] % len(nudges)]})
            st["n_continuations"] += 1
    if (
        st["calls"] >= st["cap"]
        and st["err"] is None
        and (not st.get("natural"))
        and (target - st["spent"] >= MIN_OUTPUT_TOK)
    ):
        st["err"] = "call_cap_backstop"
    return st


def query_log(st):
    return "\n\n".join((f"-- query {i + 1}\n{t['query']}" for i, t in enumerate(st["tool_log"])))
