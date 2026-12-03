from __future__ import annotations
from .. import prompts
from .base import Bed
import multiprocessing as _mp
import threading as _threading
import time as _time
from concurrent.futures import ProcessPoolExecutor as _PPE, TimeoutError as _FutTimeout, CancelledError as _Cancelled
from concurrent.futures.process import BrokenProcessPool as _Broken

try:
    import math_verify  # noqa: F401  (availability check)

    _HAVE_MV = True
except Exception:
    _HAVE_MV = False
MV_JOB_S = 60
MV_WALL_S = 600
MV_WORKERS = 8
_POOL = None
_POOL_LK = _threading.Lock()


def _mv_job(g, p):
    # Runs in a pool process (main thread), so math_verify's own signal-based timeouts work here. MV_JOB_S counts
    # only this job's run time, not its wait in the pool queue; math_verify's 5 s defaults would grade slow but
    # correct answers 0.
    import logging
    from math_verify import parse, verify

    logging.getLogger("math_verify").setLevel(logging.ERROR)
    logging.getLogger("math_verify.utils").setLevel(logging.ERROR)
    try:
        gold_e = parse(f"${g}$", parsing_timeout=MV_JOB_S)
        pred_e = parse(f"${p}$", parsing_timeout=MV_JOB_S)
    except Exception as e:
        return ("parse-fail", type(e).__name__)
    if not gold_e:
        return ("gold-unparseable", None)
    if not pred_e:
        return ("pred-unparseable", None)
    try:
        return ("ok", bool(verify(gold_e, pred_e, timeout_seconds=MV_JOB_S)))
    except Exception as e:
        return ("verify-err", type(e).__name__)


def _new_pool():
    # forkserver children import the caller's __main__ (as __mp_main__), so a script that grades HMMT needs an
    # `if __name__ == '__main__'` guard, as proactive.cli has.
    return _PPE(max_workers=MV_WORKERS, mp_context=_mp.get_context("forkserver"))


def _mv_call(g, p):
    """math_verify in a process pool. In worker threads math_verify cannot use its signal timeouts
    (timeout_seconds=None), and a single sympy simplification can hang for hours. In the pool each job has
    MV_JOB_S; MV_WALL_S (from submit, queue included) is a backstop for a hang the signal cannot interrupt. Killing
    the pool breaks the other threads' jobs too: those are resubmitted, and a pool that keeps breaking raises, so
    the cell is retried instead of graded 0."""
    global _POOL
    t0 = _time.monotonic()
    for attempt in range(4):
        with _POOL_LK:
            if _POOL is None:
                _POOL = _new_pool()
            pool = _POOL
        left = MV_WALL_S - (_time.monotonic() - t0)
        try:
            return pool.submit(_mv_job, g, p).result(timeout=max(left, 1))
        except _FutTimeout:
            _kill_pool(pool)
            return ("verify-timeout", None)
        except (_Broken, _Cancelled, RuntimeError):
            # another thread killed the pool: its job broke or was cancelled, or submit() hit a shut-down pool
            _kill_pool(pool)
    raise RuntimeError("hmmt: math_verify process pool broke 4 times")


def _kill_pool(pool):
    global _POOL
    with _POOL_LK:
        if _POOL is pool:
            _POOL = None
    for pr in list((getattr(pool, "_processes", None) or {}).values()):
        try:
            pr.kill()
        except Exception:
            pass
    pool.shutdown(wait=False, cancel_futures=True)


class Hmmt(Bed):
    name = "hmmt"
    default_frozen = "proactive/benchmarks/hmmt/v1"
    subject = "You are an expert competition mathematician. Work carefully and precisely. The final answer may be an integer, a fraction, or an exact expression (for example a radical or a multiple of pi)."
    answer_format = "Answer format: the exact value as one expression on one line -- an integer, a fraction such as 7/22, or a closed form such as 2\\sqrt{3} or \\frac{5\\pi}{4}. No words, no \\[ \\] wrappers, no decimal approximation of an exact value. Examples: 204 | 7/22 | -1/7 | 2\\sqrt{3}"
    artifact_reader = prompts.READER_SAME_MATERIAL

    def __init__(self, cfg):
        super().__init__(cfg)
        if not cfg.get("frozen"):
            raise SystemExit("hmmt: bed_cfg.frozen is required (proactive/benchmarks/hmmt/v1 is the native source)")
        self._ctxs, _, _ = self.frozen_load()

    def items(self, n_ctx, n_q, rng):
        return self.frozen_items(n_ctx, n_q, rng)

    def context_text(self, ctx_id):
        return self._ctxs[ctx_id]["context"]

    @staticmethod
    def _strip(s):
        import re

        s = (s or "").strip()
        s = re.sub("\\\\\\[|\\\\\\]", " ", s)
        if "\n" in s:
            lines = [l.strip() for l in s.splitlines() if l.strip().strip("$ \t")]
            s = lines[-1] if lines else ""
        s = s.strip("$ \t")
        m = re.search("\\\\boxed\\{(.+)\\}\\s*$", s)
        if m:
            s = m.group(1).strip()
        s = s.replace("−", "-").replace("π", "\\pi")
        s = re.sub("√\\(([^()]+)\\)", "\\\\sqrt{\\1}", s)
        s = re.sub("√\\{([^{}]+)\\}", "\\\\sqrt{\\1}", s)
        s = re.sub("√(\\d+(?:\\.\\d+)?|[a-zA-Z])", "\\\\sqrt{\\1}", s)
        return s

    def grade(self, pred, item):
        p, g = (self._strip(pred), str(item["gold"]).strip())
        if not p:
            return (0, "empty")
        if p == g.strip("$"):
            return (1, "exact-string")
        if not _HAVE_MV:
            return (0, "strict-mismatch(no-mathverify)")
        status, val = _mv_call(g.strip("$"), p)
        if status == "gold-unparseable":
            raise RuntimeError(f"hmmt gold did not parse: {g!r} ({item['q_id']})")
        if status != "ok":
            return (0, status if val is None else f"{status}:{val}")
        return (int(val), "equiv" if val else "mismatch")
