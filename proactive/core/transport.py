from __future__ import annotations
import json
import sys
import random
import re
import os
import threading
import time
import urllib.error
import urllib.request


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path, max_out_tok, max_calls=1000000):
        self.path = path
        self.max_out_tok = max_out_tok
        self.max_calls = max_calls
        self.out_tok = self.in_tok = self.cached_tok = self.rtok = 0
        self.cache_write_tok = 0
        self.calls = self.errors = 0
        self._lk = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def check(self):
        with self._lk:
            if self.out_tok >= self.max_out_tok:
                raise BudgetExceeded(
                    f"output-token ceiling hit: {self.out_tok} >= {self.max_out_tok} after {self.calls} calls"
                )
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"call ceiling hit: {self.calls} >= {self.max_calls}")

    def record(self, rec):
        with self._lk:
            self.calls += 1
            self.in_tok += rec.get("in_tok") or 0
            self.cached_tok += rec.get("cached_tok") or 0
            self.cache_write_tok += rec.get("cache_write_tok") or 0
            self.out_tok += rec.get("out_tok") or 0
            self.rtok += rec.get("rtok") or 0
            if not rec.get("ok"):
                self.errors += 1
            rec = dict(rec)
            rec["cum_out_tok"] = self.out_tok
            rec["cum_calls"] = self.calls
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def status(self):
        with self._lk:
            return {
                "calls": self.calls,
                "in_tok": self.in_tok,
                "cached_tok": self.cached_tok,
                "cache_write_tok": self.cache_write_tok,
                "out_tok": self.out_tok,
                "rtok": self.rtok,
                "errors": self.errors,
                "pct_budget": round(100 * self.out_tok / self.max_out_tok, 2),
            }

    def cost_usd(self, price):
        with self._lk:
            fresh = self.in_tok - self.cached_tok - self.cache_write_tok
            cw = price.get("cache_write", price["in"] * 1.25)
            return round(
                (
                    fresh * price["in"]
                    + self.cached_tok * price["cached"]
                    + self.cache_write_tok * cw
                    + self.out_tok * price["out"]
                )
                / 1000000.0,
                2,
            )


def _extract(d):
    txt = []
    for item in d.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    txt.append(c["text"])
    if not txt and isinstance(d.get("output_text"), str):
        txt.append(d["output_text"])
    u = d.get("usage") or {}
    itd = u.get("input_tokens_details") or {}
    det = u.get("output_tokens_details") or {}
    kinds = [item.get("type") for item in d.get("output") or []]
    return (
        "".join(txt),
        {
            "in_tok": u.get("input_tokens") or u.get("prompt_tokens") or 0,
            "cached_tok": itd.get("cached_tokens") or 0,
            "cache_write_tok": itd.get("cache_write_tokens") or 0,
            "out_tok": u.get("output_tokens") or u.get("completion_tokens") or 0,
            "rtok": det.get("reasoning_tokens") or 0,
            "status": d.get("status"),
            "incomplete": (d.get("incomplete_details") or {}).get("reason"),
            "out_kinds": ",".join((k for k in kinds if k)) or "(none)",
        },
    )


_ZERO_EFFORT_DEFAULT = {"gpt-5.6-luna": "none"}
_CACHE_MODEL_PREFIXES = ("gpt-5.6", "gpt-6")
_BP = {"prompt_cache_breakpoint": {"mode": "explicit"}}
RATE_LIMIT_WAIT_S = 3 * 3600


def _retry_hint_s(body):
    m = re.search("try again in (\\d+(?:\\.\\d+)?)\\s*(ms|s)", body or "")
    if not m:
        return 15.0
    v = float(m.group(1)) / (1000.0 if m.group(2) == "ms" else 1.0)
    return min(30.0, max(2.0, v))


def _with_breakpoints(items, max_marks=45):
    out = [dict(it) if isinstance(it, dict) else it for it in items]
    ends = [
        i
        for i, it in enumerate(out)
        if isinstance(it, dict)
        and it.get("type") == "function_call_output"
        and (
            i + 1 == len(out) or not (isinstance(out[i + 1], dict) and out[i + 1].get("type") == "function_call_output")
        )
    ]
    mark_out = set(ends[-max_marks:])
    for i, it in enumerate(out):
        if not isinstance(it, dict):
            continue
        if it.get("role") == "user":
            c = it.get("content")
            if isinstance(c, str):
                it["content"] = [{"type": "input_text", "text": c, **_BP}]
            elif isinstance(c, list) and c:
                blocks = [dict(b) for b in c]
                for b in reversed(blocks):
                    if b.get("type") == "input_text":
                        b.update(_BP)
                        break
                it["content"] = blocks
        elif it.get("type") == "function_call_output" and isinstance(it.get("output"), str):
            blk = {"type": "input_text", "text": it["output"]}
            if i in mark_out:
                blk.update(_BP)
            it["output"] = [blk]
    return out


class OpenAIResponses:
    kind = "openai_responses"

    def __init__(self, cfg):
        self.model = cfg["model"]
        self.base = cfg.get("base", "https://api.openai.com").rstrip("/")
        self.key_env = cfg.get("key_env", "OPENAI_API_KEY")
        self.key_path = cfg.get("key_path")
        self.timeout = int(cfg.get("timeout_s", 900))
        self.retries = int(cfg.get("retries", 4))
        if self.retries < 1:
            raise SystemExit("transport.retries must be >= 1")
        self.zero_effort = cfg.get("zero_effort", _ZERO_EFFORT_DEFAULT.get(self.model, ""))
        self.prompt_cache = cfg.get(
            "prompt_cache", "explicit" if self.model.startswith(_CACHE_MODEL_PREFIXES) else "off"
        )
        self.provider = cfg.get("provider")  # OpenRouter provider routing, sent with every request
        if self.prompt_cache not in ("explicit", "off"):
            raise SystemExit(f"transport.prompt_cache must be explicit|off, got {self.prompt_cache!r}")
        self.zero_effort_violations = []
        self._key()

    def _key(self):
        k = os.environ.get(self.key_env, "") if self.key_env else ""
        if not k and self.key_path:
            with open(self.key_path) as f:
                k = f.read()
        if not k.strip():
            raise SystemExit(f"no API key: set ${self.key_env} (or transport.key_path)")
        return k.strip()

    def resolved(self):
        return {
            "kind": "openai_responses",
            "model": self.model,
            "base": self.base,
            "key_env": self.key_env,
            "timeout_s": self.timeout,
            "retries": self.retries,
            "zero_effort_resolved": self.zero_effort,
            "prompt_cache": self.prompt_cache,
            "provider": self.provider,
        }

    def _reasoning(self, p, effort):
        if self.provider:
            p["provider"] = self.provider
        if effort is None:
            if self.zero_effort:
                p["reasoning"] = {"effort": self.zero_effort}
        else:
            p["reasoning"] = {"effort": effort}

    def _post(self, payload):
        return urllib.request.Request(
            self.base + "/v1/responses",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key()},
            method="POST",
        )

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
        if ledger is not None:
            ledger.check()
        p = {
            "model": self.model,
            "input": input_items,
            "store": False,
            "max_output_tokens": int(max_output_tokens),
            "include": ["reasoning.encrypted_content"],
            "tools": tools or [],
        }
        if instructions:
            p["instructions"] = instructions
        if self.prompt_cache == "explicit":
            p["prompt_cache_options"] = {"mode": "explicit"}
            p["input"] = _with_breakpoints(input_items)
        self._reasoning(p, effort)
        dump = os.environ.get("PROACTIVE_DUMP_PAYLOADS")
        if dump:
            os.makedirs(dump, exist_ok=True)
            with open(f"{dump}/{time.time():.3f}_{tag.replace('/', '_')}.json", "w") as f:
                json.dump(p, f)
        last, t0 = (None, time.time())
        attempt, rl = (0, 0)
        while attempt < self.retries:
            try:
                with urllib.request.urlopen(self._post(p), timeout=self.timeout) as r:
                    d = json.loads(r.read().decode())
                text, usage = _extract(d)
                if effort is None and usage.get("rtok"):
                    self.zero_effort_violations.append((self.model, tag, usage.get("rtok")))
                rec = {
                    "ok": True,
                    "error": None,
                    "tag": tag,
                    "model": self.model,
                    "effort": effort,
                    "latency_s": round(time.time() - t0, 2),
                    "attempt": attempt,
                    "rate_limit_waits": rl,
                    "preview": text[:200],
                    **usage,
                }
                if ledger:
                    ledger.record(rec)
                return {"output": d.get("output") or [], "text": text, **rec}
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode()[:300]
                except Exception:
                    pass
                last = f"http_{e.code}: {body}"
                if e.code == 429 and time.time() - t0 < RATE_LIMIT_WAIT_S:
                    rl += 1
                    wait = max(5.0, _retry_hint_s(body)) + random.uniform(1, 5)
                    if rl == 1 or rl % 10 == 0:
                        print(
                            f"  [429] {tag}: wait {wait:.0f}s (#{rl}, {time.time() - t0:.0f}s so far) {body[:160]!r}",
                            file=sys.stderr,
                            flush=True,
                        )
                    time.sleep(wait)
                    continue
                if e.code in (429, 500, 502, 503, 504, 520, 521, 522, 524, 525, 529):
                    time.sleep(min(30, 2**attempt * 2))
                    attempt += 1
                    continue
                break
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(min(20, 2**attempt))
                attempt += 1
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
        }
        if ledger:
            ledger.record(rec)
        return {"output": [], "text": "", **rec}

    def chat(self, *, messages, system=None, max_tokens=2048, effort=None, ledger=None, tag="", temperature=None):
        if ledger is not None:
            ledger.check()
        inp = [
            {
                "role": m["role"],
                "content": [
                    {"type": "output_text" if m["role"] == "assistant" else "input_text", "text": m["content"]}
                ],
            }
            for m in messages
        ]
        p = {"model": self.model, "input": inp, "max_output_tokens": int(max_tokens), "tools": []}
        if system:
            p["instructions"] = system
        self._reasoning(p, effort)
        dump = os.environ.get("PROACTIVE_DUMP_PAYLOADS")
        if dump:
            os.makedirs(dump, exist_ok=True)
            with open(f"{dump}/{time.time():.3f}_{tag.replace('/', '_')}.json", "w") as f:
                json.dump(p, f)
        last, t0 = (None, time.time())
        attempt = 0
        while attempt < self.retries:
            try:
                with urllib.request.urlopen(self._post(p), timeout=self.timeout) as r:
                    d = json.loads(r.read().decode())
                text, usage = _extract(d)
                if not text:
                    last = f"empty_text status={usage.get('status')} incomplete={usage.get('incomplete')} out_kinds=[{usage.get('out_kinds')}] out_tok={usage.get('out_tok')} rtok={usage.get('rtok')}"
                    if usage.get("incomplete") == "max_output_tokens":
                        rec = {
                            "ok": False,
                            "error": "truncated_no_text",
                            "tag": tag,
                            "model": self.model,
                            "effort": effort,
                            "latency_s": round(time.time() - t0, 2),
                            "attempt": attempt,
                            **usage,
                        }
                        if ledger:
                            ledger.record(rec)
                        return {"text": "", **rec}
                    time.sleep(1.5 * (attempt + 1))
                    attempt += 1
                    continue
                if effort is None and usage.get("rtok"):
                    self.zero_effort_violations.append((self.model, tag, usage.get("rtok")))
                rec = {
                    "ok": True,
                    "error": None,
                    "tag": tag,
                    "model": self.model,
                    "effort": effort,
                    "latency_s": round(time.time() - t0, 2),
                    "attempt": attempt,
                    "preview": text[:200],
                    **usage,
                }
                if ledger:
                    ledger.record(rec)
                return {"text": text, **rec}
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode()[:300]
                except Exception:
                    pass
                last = f"http_{e.code}: {body}"
                if e.code in (429, 500, 502, 503, 504, 520, 521, 522, 524, 525, 529):
                    attempt += 1
                    time.sleep(min(30, 2**attempt * 2))
                    continue
                break
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(min(20, 2**attempt))
                attempt += 1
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
        }
        if ledger:
            ledger.record(rec)
        return {"text": "", **rec}


def make_transport(cfg):
    from .transport_chat import ChatCompletions

    kinds = {"openai_responses": OpenAIResponses, "openrouter": ChatCompletions, "vllm": ChatCompletions}
    kind = cfg.get("kind", "openai_responses")
    if kind not in kinds:
        raise SystemExit(f"unknown transport {kind!r}; have {list(kinds)}")
    return kinds[kind](cfg)


def ntok_factory():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return (lambda s: len(enc.encode(s or "")), "o200k_base")
    except Exception:
        return (lambda s: max(1, len(s or "") // 4), "chars/4 (ESTIMATE)")
