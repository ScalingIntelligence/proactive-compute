from __future__ import annotations
from .. import prompts
from .base import Bed


class Mir(Bed):
    name = "mir"
    default_frozen = "proactive/benchmarks/mir/v1"
    subject = "The context holds many input->output examples of a hidden function. Infer what the function does, then apply it to the target input."
    answer_format = "Answer format: the output value as one strict Python literal, written EXACTLY like the example outputs -- copy their wrapping: if example outputs look like [3, 1] write a list, if they are bare text like abcd write the bare text, if they are quoted keep the quotes. Examples: [5] | kabfngpd | 'x-y' | [2, 7, 1]"
    artifact_reader = prompts.READER_SAME_MATERIAL

    def __init__(self, cfg):
        super().__init__(cfg)
        self._ctx = {}

    def items(self, n_ctx, n_q, rng):
        its = self.frozen_items(n_ctx, n_q, rng)
        ctxs, _, _ = self.frozen_load()
        self._ctx.update({c: r["context"] for c, r in ctxs.items()})
        return its

    def context_text(self, ctx_id):
        return self._ctx[ctx_id]

    def grade(self, pred, item):
        norm = lambda s: "".join(str(s).split()).removeprefix("Output:").strip("`'\" ")
        p, g = (norm(pred or ""), norm(item["gold"]))
        if p == "":
            return (0, "mismatch")
        if p == g:
            return (1, "exact")
        import ast

        def _val(s):
            try:
                return ast.literal_eval(s)
            except (ValueError, SyntaxError):
                return s

        pv, gv = (_val(p), _val(g))
        if pv == gv or str(pv) == str(gv):
            return (1, "literal-equal")
        for a, b in ((pv, gv), (gv, pv)):
            if isinstance(a, list) and len(a) == 1 and (a[0] == b or str(a[0]) == str(b)):
                return (1, "singleton-unwrap")
        return (0, "mismatch")
