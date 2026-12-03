from __future__ import annotations
from .. import prompts
from .base import Bed


class Arc(Bed):
    name = "arc"
    default_frozen = "proactive/benchmarks/arc/v1"
    subject = "You are solving an abstract reasoning puzzle. The context holds the demonstration pairs. Each grid is rows of digits 0-9, where 0 is the background. Infer the single transformation rule that maps every input grid to its output grid, then apply it."
    answer_format = "Answer format: the output grid only -- one row per line, digits separated by single spaces, no labels and no commentary. Example of a full answer:\n0 3 0\n3 3 3\n0 3 0"
    artifact_reader = prompts.READER_SAME_MATERIAL

    def __init__(self, cfg):
        super().__init__(cfg)
        self._ctx = {}

    def items(self, n_ctx, n_q, rng):
        # one question per task: the first test input
        its = [i for i in self.frozen_items(n_ctx, n_q, rng) if i.get("test_idx") == 0]
        ctxs, _, _ = self.frozen_load()
        self._ctx.update({c: r["context"] for c, r in ctxs.items()})
        return its

    def context_text(self, ctx_id):
        return self._ctx[ctx_id]

    def grade(self, pred, item):
        norm = lambda s: "\n".join((" ".join(ln.split()) for ln in str(s).strip().splitlines() if ln.strip()))
        p, g = (norm(pred), norm(item["gold"]))
        return (int(p == g), "exact" if p == g else f"got{len(p.splitlines())}x rows vs {len(g.splitlines())}")
