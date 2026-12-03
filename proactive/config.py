from __future__ import annotations
import json
from .core.budget import REFLECT_TAIL_TOK
from .core.transport import make_transport, ntok_factory
from .methods import parse_arms

TOP_KEYS = {
    "run_name",
    "outdir",
    "bed",
    "bed_cfg",
    "transport",
    "grid",
    "budgets",
    "workers",
    "price",
    "acknowledge_asymmetric",
    "notes",
    "answer_backtrack",
    "d_replay_trim",
    "answer_tags",
    "d_replay_encrypted",
    "budget_guard_tok",
    "core_gate",
    "contract_tags",
    "answer_nudge",
    "continuations",
    "prompt_variant",
    "budget_mode",
    "memory_transform",
    "reflect_variant",
    "reflect_sees_query",
    "natural_stop",
    "require_chains",
}
GRID_KEYS = {"n_ctx", "n_q", "seeds", "seed_list", "arms", "t_budgets"}
BUDGET_KEYS = {"max_out_tok", "call_cap_mult", "answer_tok", "reflect_tail_tok", "neutral_target_tok", "artifact_cap"}
WORKER_KEYS = {"cells", "reflect"}
DEFAULT_PRICE = {"in": 0.25, "cached": 0.025, "out": 2.0}


def _check(raw, path):
    """Clean errors for missing keys and wrong types, before any model is called."""
    for k in ("run_name", "outdir", "bed", "transport", "grid"):
        if k not in raw:
            raise SystemExit(f"{path}: missing required key {k!r}")
    for k in ("n_ctx", "n_q", "arms", "t_budgets"):
        if k not in raw["grid"]:
            raise SystemExit(f"{path}: missing required key grid.{k}")
    g = raw["grid"]
    if not (
        isinstance(g["t_budgets"], list)
        and g["t_budgets"]
        and all(isinstance(t, int) and t > 0 for t in g["t_budgets"])
    ):
        raise SystemExit(f"{path}: grid.t_budgets must be a non-empty list of positive integers")
    if not (isinstance(g["arms"], list) and g["arms"]):
        raise SystemExit(f"{path}: grid.arms must be a non-empty list")
    for k in ("n_ctx", "n_q"):
        if not (isinstance(g[k], int) and g[k] > 0):
            raise SystemExit(f"{path}: grid.{k} must be a positive integer")
    for sub in ("workers",):
        for k, v in raw.get(sub, {}).items():
            if not (isinstance(v, int) and v > 0):
                raise SystemExit(f"{path}: {sub}.{k} must be a positive integer")
    for k, v in raw.items():
        if k in BOOL_KEYS and not isinstance(v, bool):
            raise SystemExit(f"{path}: {k} must be true or false, got {v!r}")


BOOL_KEYS = {
    "acknowledge_asymmetric",
    "answer_backtrack",
    "answer_tags",
    "d_replay_trim",
    "reflect_sees_query",
    "natural_stop",
    "require_chains",
    "d_replay_encrypted",
    "core_gate",
}


class RunConfig:
    def __init__(self, path):
        raw = json.load(open(path))
        _check(raw, path)
        for k, keys in (("(top level)", TOP_KEYS),):
            unknown = set(raw) - keys
            if unknown:
                raise SystemExit(f"config {k}: unknown keys {sorted(unknown)}")
        for sub, keys in (("grid", GRID_KEYS), ("budgets", BUDGET_KEYS), ("workers", WORKER_KEYS)):
            unknown = set(raw.get(sub, {})) - keys
            if unknown:
                raise SystemExit(f"config {sub}: unknown keys {sorted(unknown)}")
        self.path = path
        self.run_name = raw["run_name"]
        self.outdir = raw["outdir"]
        self.bed_name = raw["bed"]
        self.bed_cfg = raw.get("bed_cfg", {})
        self.transport_cfg = raw["transport"]
        self.acknowledge_asymmetric = bool(raw.get("acknowledge_asymmetric"))
        g = raw["grid"]
        self.n_ctx = int(g["n_ctx"])
        self.n_q = int(g["n_q"])
        self.seed_list = [int(s) for s in g["seed_list"]] if g.get("seed_list") else list(range(int(g.get("seeds", 1))))
        self.seeds = len(self.seed_list)
        self.arms = list(g["arms"])
        self.r_arms, self.direct_arms = parse_arms(self.arms)
        self.t_budgets = [int(t) for t in g["t_budgets"]]
        b = raw.get("budgets", {})
        self.max_out_tok = int(b.get("max_out_tok", 3000000))
        self._call_cap_mult = b.get("call_cap_mult")
        self._answer_tok = b.get("answer_tok")
        self.reflect_tail_tok = int(b.get("reflect_tail_tok", REFLECT_TAIL_TOK))
        self.neutral_target_tok = b.get("neutral_target_tok")
        self.artifact_cap = int(b["artifact_cap"]) if b.get("artifact_cap") else None
        w = raw.get("workers", {})
        self.cell_workers = int(w.get("cells", 6))
        self.reflect_workers = int(w.get("reflect", 4))
        self.price = raw.get("price", DEFAULT_PRICE)
        self.answer_backtrack = bool(raw.get("answer_backtrack", True))
        self.answer_tags = bool(raw.get("answer_tags", True))
        self.d_replay_trim = bool(raw.get("d_replay_trim", True))
        self.memory_transform = raw.get("memory_transform")
        self.reflect_variant = raw.get("reflect_variant", "neutral")
        self.reflect_sees_query = bool(raw.get("reflect_sees_query", False))
        self.natural_stop = bool(raw.get("natural_stop", False))
        self.require_chains = bool(raw.get("require_chains", False))
        if self.reflect_variant not in ("neutral", "anticipate", "noanticipate"):
            raise SystemExit(f"reflect_variant must be neutral|anticipate|noanticipate, got {self.reflect_variant!r}")
        self.d_replay_encrypted = bool(raw.get("d_replay_encrypted", True))
        self.budget_guard_tok = int(raw.get("budget_guard_tok", 256))
        self.contract_tags = raw.get("contract_tags") is not False
        self.answer_nudge_override = raw.get("answer_nudge")
        self.continuations = raw.get("continuations")
        self.core_gate = bool(raw.get("core_gate", True))
        self.prompt_variant = raw.get("prompt_variant", "neutral")
        if self.prompt_variant not in ("neutral", "legacy"):
            raise SystemExit(f"prompt_variant must be neutral|legacy, got {self.prompt_variant!r}")
        self.budget_mode = raw.get("budget_mode", "generated")
        if self.budget_mode not in ("generated", "total"):
            raise SystemExit(f"budget_mode must be generated|total, got {self.budget_mode!r}")
        self.raw = raw
        pts = sorted(set(self.r_arms) | set(self.direct_arms))
        gaps = [b_ - a_ for a_, b_ in zip(pts, pts[1:])]
        if any((gap <= self.reflect_tail_tok for gap in gaps)):
            raise SystemExit(
                f"checkpoint spacing {min(gaps)} <= reflect_tail_tok {self.reflect_tail_tok}: the narrow arm would be toolless"
            )
        self.transport = None
        self.ntok, self.encoder = ntok_factory()

    @property
    def max_r(self):
        return max(self.r_arms + self.direct_arms) if self.r_arms or self.direct_arms else 0

    def build_transport(self):
        self.transport = make_transport(self.transport_cfg)
        return self.transport

    def call_cap_mult(self, bed):
        return int(self._call_cap_mult if self._call_cap_mult is not None else bed.call_cap_mult)

    def answer_tok(self, bed):
        return int(self._answer_tok if self._answer_tok is not None else bed.answer_tok_default)
