from __future__ import annotations
from .. import prompts


class Tool:
    def __init__(self, schema, exec_fn, *, multi=False, open_fn=None, close_fn=None, out_cap=4000):
        self.schema = schema
        self.exec = exec_fn
        self.multi = multi
        self._open, self._close = (open_fn, close_fn)
        self.out_cap = out_cap

    def open(self, ctx_id, arm=None):
        return self._open(ctx_id, arm) if self._open else ctx_id

    def close(self, handle):
        if self._close:
            self._close(handle)

    def call(self, handle, name, args):
        if self.multi:
            return self.exec(handle, name, args)
        if "query" not in args:
            return "tool error: missing `query` argument"
        return self.exec(handle, args["query"])


class Bed:
    name = "?"
    asymmetric = False
    solver_tool = True
    answer_tok_default = 8192
    call_cap_mult = 1
    subject = "Your task is to reason through problems step by step."
    reflect_explore = ""
    reflect_explore_legacy = None
    answer_format = None
    answer_nudge = None
    answer_explains = False
    answer_fences = False

    def _nudge(self, tags=True):
        return prompts.answer_nudge(
            self.answer_format, tags=tags, explains=self.answer_explains, fences=self.answer_fences
        )

    @property
    def prompt_variant(self):
        return getattr(getattr(self, "run", None), "prompt_variant", "neutral")

    @property
    def think_system(self):
        return prompts.solver_system(self.subject, self.prompt_variant)

    def reflect_explore_for(self, variant=None):
        v = variant or self.prompt_variant
        if v == "legacy" and self.reflect_explore_legacy is not None:
            return self.reflect_explore_legacy
        return self.reflect_explore

    default_frozen = None

    def __init__(self, cfg):
        self.cfg = cfg
        if not self.answer_format:
            raise SystemExit(
                f"bed {self.name}: answer_format is required (the <answer>-tag contract, prompts.answer_nudge)"
            )
        self.answer_nudge = self._nudge()
        if not cfg.get("frozen") and self.default_frozen:
            cfg["frozen"] = self.default_frozen
        if self.solver_tool is False and (not self.asymmetric):
            raise SystemExit(f"bed {self.name}: solver_tool=False requires asymmetric=True (reflect/test symmetry)")

    def items(self, n_ctx, n_q, rng):
        raise NotImplementedError

    def context_text(self, ctx_id):
        raise NotImplementedError

    def grade(self, pred, item):
        raise NotImplementedError

    question_tail = ""
    artifact_reader = None

    def artifact_request(self, cap=None):
        if not self.artifact_reader:
            raise SystemExit(f"bed {self.name}: r arms are not enabled (no artifact_reader); use d arms")
        return prompts.artifact_request(self.artifact_reader, cap)

    def question_tail_for(self, item):
        return self.question_tail

    def user_turn(self, item, artifact):
        return f"<context>\n{self.context_text(item['ctx_id'])}\n</context>\n\nMemory block:\n<memory>\n{artifact}\n</memory>\n\n<question>\n{item['question']}\n</question>{self.question_tail_for(item)}\n\n{prompts.SOLVE_PHASE}"

    def tools(self):
        return None

    def static_arms(self):
        return {}

    def bind(self, run, ledger):
        self.run, self.judge_ledger = (run, ledger)
        if self.answer_format and (not run.contract_tags):
            self.answer_nudge = self._nudge(tags=False)
        if run.answer_nudge_override is not None:
            self.answer_nudge = run.answer_nudge_override

    def frozen_load(self, verify_env=False):
        if not hasattr(self, "_fz"):
            from ..data import frozen

            self._fz = frozen.load(self.cfg["frozen"], verify_env=verify_env)
        return self._fz

    def frozen_items(self, n_ctx, n_q, rng, exclude=()):
        from ..data import frozen

        return frozen.items(self.cfg["frozen"], n_ctx, n_q, rng, self.cfg.get("subset"), exclude)
