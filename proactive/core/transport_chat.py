from __future__ import annotations
import json
import os
import re
import random
import threading
import time
import urllib.error
import urllib.request


def _items_to_messages(input_items, instructions, reasoning_field=False):
    """Convert Responses-style input items to chat-completions messages.

    reasoning_field (transport cfg `reasoning_field`): replay visible reasoning in the `reasoning` field of the
    assistant message it preceded, instead of as a separate assistant text message. Chat templates with a separate
    reasoning channel (e.g. Muse Spark) then render it as reasoning rather than as a past final answer."""
    msgs = []
    pending = []
    if instructions:
        msgs.append({"role": "system", "content": instructions})

    def take(m):
        if pending:
            m["reasoning"] = "\n\n".join(pending)
            pending.clear()
        return m

    def flush():
        if pending:
            msgs.append(take({"role": "assistant", "content": ""}))

    for it in input_items:
        t = it.get("type")
        if t is None and "role" in it:
            c = it["content"]
            if isinstance(c, list):
                c = "".join((p.get("text", "") for p in c))
            if it["role"] == "assistant":
                msgs.append(take({"role": "assistant", "content": c}))
            else:
                flush()
                msgs.append({"role": it["role"], "content": c})
        elif t == "message":
            txt = "".join((p.get("text", "") for p in it.get("content") or []))
            if it.get("role", "assistant") == "assistant":
                msgs.append(take({"role": "assistant", "content": txt}))
            else:
                flush()
                msgs.append({"role": it.get("role"), "content": txt})
        elif t == "reasoning":
            txt = "".join((s.get("text", "") for s in it.get("summary") or []))
            txt = it.get("_visible_reasoning") or txt
            if txt:
                if reasoning_field:
                    pending.append(txt)
                else:
                    msgs.append({"role": "assistant", "content": txt})
        elif t == "function_call":
            call = {
                "id": it["call_id"],
                "type": "function",
                "function": {"name": it.get("name", "tool"), "arguments": it["arguments"]},
            }
            if msgs and msgs[-1].get("role") == "assistant" and msgs[-1].get("tool_calls") and (not pending):
                msgs[-1]["tool_calls"].append(call)
            else:
                msgs.append(take({"role": "assistant", "content": None, "tool_calls": [call]}))
        elif t == "function_call_output":
            flush()
            msgs.append({"role": "tool", "tool_call_id": it["call_id"], "content": it["output"]})
    flush()
    return msgs


_MK_BLOCK = re.compile(
    r"(?:<\|start\|>assistant to=[^<]*<\|message\|>\s*)?<atem:function_calls>(.*?)</atem:function_calls>(?:\s*<\|(?:eom|eot|call)\|>)?",
    re.S,
)
_MK_INVOKE = re.compile(r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', re.S)
_MK_PARAM = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _markup_calls(text, tools):
    """markup_calls (transport cfg `markup_calls`): turn complete Muse Spark call blocks
    (`<atem:function_calls>...</atem:function_calls>`) that the server's tool parser left in the text into function
    calls to an offered tool, and cut the block from the text. Incomplete blocks and unknown tools stay as text."""
    props = {
        t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools or []
    }
    calls, keep, last = [], [], 0
    for m in _MK_BLOCK.finditer(text or ""):
        inv = _MK_INVOKE.findall(m.group(1))
        if not inv or any(n not in props for n, _ in inv):
            continue
        for n, b in inv:
            args = {}
            for k, v in _MK_PARAM.findall(b):
                if (props[n].get(k) or {}).get("type", "string") == "string":
                    args[k] = v
                else:
                    try:
                        args[k] = json.loads(v)
                    except ValueError:
                        args[k] = v
            calls.append(
                {
                    "type": "function_call",
                    "call_id": "mk_%08x" % random.getrandbits(32),
                    "name": n,
                    "arguments": json.dumps(args, ensure_ascii=False),
                }
            )
        keep.append(text[last : m.start()])
        last = m.end()
    if not calls:
        return text, []
    keep.append(text[last:])
    return "".join(keep).strip(), calls


def _tools_to_chat(tools):
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {}),
            },
        }
        for t in tools
    ]


WINDOW_ERR = (
    "maximum context length",
    "max_model_len",
    "context length is",
    "window_full",
    "context_length_exceeded",
    "exceeds the context window",
)
TRIMMED = "(tool output removed to fit the context window)"


def is_window_error(e):
    e = str(e or "")
    return (
        "window_full" in e
        or ("No endpoints found" in e and "Context Length" in e)
        or (("http_400" in e or "http_413" in e) and any((k in e for k in WINDOW_ERR)))
    )


class ChatCompletions:
    KIND_DEFAULTS = {
        "openrouter": {"base": "https://openrouter.ai/api", "key_env": "OPENROUTER_API_KEY"},
        "vllm": {"base": None, "key_env": None},
    }

    def __init__(self, cfg):
        kind = cfg.get("kind", "openrouter")
        d = self.KIND_DEFAULTS[kind]
        self.kind = kind
        self.model = cfg["model"]
        self.base = (cfg.get("base") or d["base"] or "").rstrip("/")
        if not self.base:
            raise SystemExit(f"transport {kind}: `base` is required")
        self.key_env = cfg.get("key_env", d["key_env"])
        self.timeout = int(cfg.get("timeout_s", 900))
        self.retries = int(cfg.get("retries", 4))
        if self.retries < 1:
            raise SystemExit("transport.retries must be >= 1")
        self.reasoning = bool(cfg.get("reasoning", True))
        self.no_think = bool(cfg.get("no_think", False))
        self.no_think_kwargs = cfg.get("no_think_kwargs") or {"enable_thinking": False}
        self.think_kwargs = cfg.get("think_kwargs")
        self.zero_effort = cfg.get("zero_effort", "")
        self.temperature = cfg.get("temperature")
        self.provider = cfg.get("provider")
        self.zero_effort_violations = []
        self.reasoning_field = bool(cfg.get("reasoning_field", False))
        self.markup_calls = bool(cfg.get("markup_calls", False))
        self.window = int(cfg.get("window") or 0)
        self.window_margin = int(cfg.get("window_margin", 128))
        self.min_answer_tok = int(cfg.get("min_answer_tok", 1024))
        self._window_probed = bool(self.window)
        self._window_lk = threading.Lock()
        if self.key_env and (not os.environ.get(self.key_env)):
            raise SystemExit(f"no API key: set ${self.key_env}")

    def resolved(self):
        return {
            "kind": self.kind,
            "model": self.model,
            "base": self.base,
            "key_env": self.key_env,
            "timeout_s": self.timeout,
            "reasoning": self.reasoning,
            "no_think": self.no_think,
            "no_think_kwargs": self.no_think_kwargs,
            "think_kwargs": self.think_kwargs,
            "zero_effort": self.zero_effort,
            "provider": self.provider,
            "window": self.get_window(),
            "window_margin": self.window_margin,
            "min_answer_tok": self.min_answer_tok,
            "reasoning_field": self.reasoning_field,
            "markup_calls": self.markup_calls,
            "construct_note": "chat-completions transport: visible-reasoning replay only; no encrypted chain state",
        }

    @property
    def count_tokens(self):
        return self._count_tokens if self.kind == "vllm" else None

    def _count_tokens(self, text):
        req = urllib.request.Request(
            self.base + "/tokenize",
            data=json.dumps({"model": self.model, "prompt": text or ""}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(json.load(r)["count"])

    def get_window(self):
        """Served context length: cfg `window`, else vLLM's max_model_len from /v1/models (0 = unknown, no fitting)."""
        if not self._window_probed and self.kind == "vllm":
            with self._window_lk:
                if not self._window_probed:
                    try:
                        with urllib.request.urlopen(self.base + "/v1/models", timeout=30) as r:
                            data = json.load(r).get("data") or []
                        m = next((x for x in data if x.get("id") == self.model), data[0] if data else {})
                        self.window = int(m.get("max_model_len") or 0)
                        self._window_probed = True
                    except Exception:
                        pass
        return self.window

    def _prompt_tok(self, msgs, tools, kwargs):
        body = {"model": self.model, "messages": msgs, "add_generation_prompt": True}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        for with_tools in (True, False) if tools else (False,):
            if with_tools:
                body["tools"] = tools
            else:
                body.pop("tools", None)
            try:
                req = urllib.request.Request(
                    self.base + "/tokenize",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    n = int(json.load(r)["count"])
                return n if with_tools or not tools else n + len(json.dumps(tools)) // 2
            except Exception:
                continue
        return None

    def _fit(self, msgs, tools, kwargs, max_tokens, reserve, trim, exact=False):
        """Size max_tokens to the room left in the served window (prompt + reserve + margin + max_tokens <= window).
        trim=True (forced answer, and the study's r-arm artifact request): when the room is below min_answer_tok, replace the oldest test-time tool
        outputs, then the oldest test-time reasoning segments, with a marker; never the memory (first user turn)."""
        W = self.get_window()
        if not W:
            return (msgs, max_tokens, {})
        est = len(json.dumps(msgs)) // 2 + (len(json.dumps(tools)) // 2 if tools else 0)
        if not exact and est + max_tokens + reserve + self.window_margin <= W:
            return (msgs, max_tokens, {})
        p = self._prompt_tok(msgs, tools, kwargs)
        if p is None:
            return (msgs, max_tokens, {"window": W, "prompt_tok": None})
        info = {"window": W, "prompt_tok": p}
        room = W - p - reserve - self.window_margin
        want = min(max_tokens, self.min_answer_tok)
        if trim and room < want:
            first_user = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
            last = len(msgs) - 2
            order = [
                i
                for i, m in enumerate(msgs)
                if first_user < i < last and m.get("role") == "tool" and m.get("content") != TRIMMED
            ]
            order += [
                i
                for i, m in enumerate(msgs)
                if first_user < i < last
                and m.get("role") == "assistant"
                and (
                    (
                        isinstance(m.get("content"), str)
                        and m["content"] not in ("", TRIMMED)
                        and (not m.get("tool_calls"))
                    )
                    or m.get("reasoning") not in (None, "", TRIMMED)
                )
            ]
            msgs = [dict(m) for m in msgs]
            n_trim, p0 = (0, p)
            while order and room < want:
                need, take = (want - room, [])
                while (
                    order
                    and sum(
                        (len(str(msgs[i]["content"] or "")) + len(str(msgs[i].get("reasoning") or "")) for i in take)
                    )
                    // 3
                    < need * 1.2
                ):
                    take.append(order.pop(0))
                for i in take:
                    if msgs[i].get("reasoning"):
                        msgs[i]["reasoning"] = TRIMMED
                    if not msgs[i].get("tool_calls"):
                        msgs[i]["content"] = TRIMMED
                n_trim += len(take)
                p2 = self._prompt_tok(msgs, tools, kwargs)
                if p2 is None:
                    # keep the last count: an upper bound now that more was trimmed (min_out guard still applies)
                    break
                p = p2
                room = W - p - reserve - self.window_margin
            info.update({"prompt_tok": p, "trimmed_msgs": n_trim, "trimmed_tok": p0 - (p or p0)})
        if room < max_tokens:
            info["capped_from"] = max_tokens
        return (msgs, max(0, min(max_tokens, room)), info)

    def _post(self, payload):
        hdrs = {"Content-Type": "application/json"}
        if self.key_env:
            hdrs["Authorization"] = "Bearer " + os.environ[self.key_env]
        return urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(payload).encode(), headers=hdrs, method="POST"
        )

    def _payload(self, msgs, tools, effort, max_tokens, temperature=None):
        p = {"model": self.model, "messages": msgs, "max_tokens": int(max_tokens)}
        if self.provider:
            p["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        if "openrouter" in self.base:
            p["usage"] = {"include": True}
        temperature = self.temperature if temperature is None else temperature
        if temperature is not None:
            p["temperature"] = temperature
        if tools:
            p["tools"] = tools
        if effort is None:
            if self.no_think:
                p["chat_template_kwargs"] = dict(self.no_think_kwargs)
            elif self.zero_effort:
                p["reasoning"] = {"effort": self.zero_effort}
            elif self.reasoning:
                p["reasoning"] = {"enabled": False}
        else:
            if self.think_kwargs:
                p["chat_template_kwargs"] = dict(self.think_kwargs)
            if self.reasoning:
                p["reasoning"] = {"effort": "high" if effort == "max" else effort}
        return p

    RATE_LIMIT_WAIT_S = 3600

    def _call(self, payload, ledger, tag, effort, extra=None):
        if ledger is not None:
            ledger.check()
        last, t0 = (None, time.time())
        attempt, rl = (0, 0)
        while attempt < self.retries:
            try:
                with urllib.request.urlopen(self._post(payload), timeout=self.timeout) as r:
                    d = json.loads(r.read().decode())
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                u = d.get("usage") or {}
                det = u.get("completion_tokens_details") or {}
                rtok = det.get("reasoning_tokens") or 0
                text = msg.get("content") or ""
                vis_reason = msg.get("reasoning") or msg.get("reasoning_content") or ""
                if vis_reason and (not rtok):
                    rtok = self._count_tokens(vis_reason) if self.kind == "vllm" else max(1, len(vis_reason) // 4)
                if effort is None and rtok:
                    self.zero_effort_violations.append((self.model, tag, rtok))
                served = d.get("provider")
                if self.provider and served and (served.lower() != self.provider.lower()):
                    last = f"provider_mismatch: served by {served}, pinned {self.provider}"
                    break
                rec = {
                    "ok": True,
                    "error": None,
                    "tag": tag,
                    "model": self.model,
                    "effort": effort,
                    "served_model": d.get("model"),
                    "provider": served,
                    "latency_s": round(time.time() - t0, 2),
                    "attempt": attempt,
                    "preview": text[:200],
                    "in_tok": u.get("prompt_tokens") or 0,
                    "cached_tok": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                    "out_tok": u.get("completion_tokens") or 0,
                    "cost": u.get("cost"),
                    "ts": round(time.time(), 1),
                    "rtok": rtok,
                    "status": "incomplete" if ch.get("finish_reason") == "length" else "completed",
                    "incomplete": "max_output_tokens" if ch.get("finish_reason") == "length" else None,
                    "out_kinds": "message",
                    "finish_reason": ch.get("finish_reason"),
                    "max_tokens": payload.get("max_tokens"),
                    **(extra or {}),
                }
                mk = []
                if self.markup_calls and payload.get("tools"):
                    vis_reason, mk_r = _markup_calls(vis_reason, payload["tools"])
                    text, mk = _markup_calls(text, payload["tools"])
                    mk = mk_r + mk
                    if mk:
                        rec["markup_calls"] = len(mk)
                if (
                    self.markup_calls
                ):  # monitoring: call markup still in the text, and whether tools were offered (tail calls offer none)
                    rec["tools_offered"] = bool(payload.get("tools"))
                    rec["markup_left"] = (text or "").count("<atem:function_calls>") + (vis_reason or "").count(
                        "<atem:function_calls>"
                    )
                if ledger:
                    ledger.record(rec)
                out_items = []
                if vis_reason:
                    out_items.append({"type": "reasoning", "summary": [], "_visible_reasoning": vis_reason})
                for tc in msg.get("tool_calls") or []:
                    out_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.get("id"),
                            "name": (tc.get("function") or {}).get("name"),
                            "arguments": (tc.get("function") or {}).get("arguments"),
                        }
                    )
                if text:
                    out_items.append(
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                    )
                out_items += mk
                return {"output": out_items, "text": text, **rec}
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode()[:300]
                except Exception:
                    pass
                last = f"http_{e.code}: {body}"
                if e.code == 429 and time.time() - t0 < self.RATE_LIMIT_WAIT_S:
                    rl += 1
                    time.sleep(min(120, 10 * 2 ** min(rl, 4)) + random.uniform(0, 10))
                    continue
                if e.code in (429, 500, 502, 503, 504, 520, 521, 522, 524, 525, 529):
                    attempt += 1
                    time.sleep(min(30, 2**attempt * 2))
                    continue
                break
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                attempt += 1
                time.sleep(min(20, 2**attempt))
        rec = {
            "ok": False,
            "error": last,
            "tag": tag,
            "model": self.model,
            "effort": effort,
            "latency_s": round(time.time() - t0, 2),
            "in_tok": 0,
            "out_tok": 0,
            "rtok": 0,
            "status": None,
            "incomplete": None,
            "max_tokens": payload.get("max_tokens"),
            **(extra or {}),
        }
        if ledger:
            ledger.record(rec)
        return {"output": [], "text": "", **rec}

    def respond(
        self,
        *,
        input_items,
        instructions=None,
        tools=None,
        effort="high",
        max_output_tokens=2048,
        ledger=None,
        tag="",
        reserve=0,
        trim=False,
    ):
        """reserve: tokens kept free after this call (thinking keeps room for the forced answer).
        trim: the forced answer may drop old test-time tool outputs to fit (see _fit).
        A call that cannot get MIN_OUT tokens returns error `window_full: ...` without calling the server."""
        msgs = _items_to_messages(input_items, instructions, self.reasoning_field)
        tools = _tools_to_chat(tools)
        kw = self._payload([], None, effort, 1).get("chat_template_kwargs")
        min_out = min(max_output_tokens, 64 if trim else 16)
        for exact in (False, True):
            fm, mt, info = self._fit(msgs, tools, kw, max_output_tokens, reserve, trim, exact=exact)
            if info.get("prompt_tok") and mt < min_out:
                rec = {
                    "ok": False,
                    "error": f"window_full: prompt {info['prompt_tok']} tok + reserve {reserve} leaves {mt} of the {info['window']}-token window (maximum context length)",
                    "tag": tag,
                    "model": self.model,
                    "effort": effort,
                    "latency_s": 0.0,
                    "in_tok": 0,
                    "out_tok": 0,
                    "rtok": 0,
                    "status": None,
                    "incomplete": None,
                    "max_tokens": mt,
                    **info,
                }
                if ledger:
                    ledger.record(rec)
                return {"output": [], "text": "", **rec}
            r = self._call(self._payload(fm, tools, effort, mt), ledger, tag, effort, extra=info)
            if (
                r["ok"]
                or exact
                or info.get("prompt_tok")
                or (not is_window_error(r["error"]))
                or (not self.get_window())
            ):
                return r
        return r

    def chat(self, *, messages, system=None, max_tokens=2048, effort=None, ledger=None, tag="", temperature=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        r = self._call(self._payload(msgs, None, effort, max_tokens, temperature=temperature), ledger, tag, effort)
        if r["ok"] and (not r["text"]):
            r = {
                **r,
                "ok": False,
                "error": r.get("error")
                or f"empty_text (finish_reason={r.get('finish_reason')}, out_tok={r.get('out_tok')}, rtok={r.get('rtok')})",
            }
        return r
