from __future__ import annotations
import os
from .. import prompts
from . import graders
from .base import Bed

DATA = "data"


class Aime(Bed):
    name = "aime"
    LEAKY = {"aime24-1", "aime24-17"}
    subject = "You are an expert competition mathematician. Work carefully and precisely; final answers to these problems are integers from 0 to 999."
    answer_format = (
        "Answer format: a single integer between 0 and 999 -- no words, no units, no LaTeX. Examples: 204 | 73 | 0"
    )
    artifact_reader = prompts.READER_SAME_MATERIAL

    def __init__(self, cfg):
        super().__init__(cfg)
        self._ctx = {}
        self._ds = cfg.get("hf_dataset", "letta-ai/stateful-aime-2024")
        year = self._ds.rstrip("/").rsplit("-", 1)[-1]
        self._prefix = f"aime{year[2:]}" if year.isdigit() else "aime24"
        self._exclude = set(cfg.get("exclude", [])) | self.LEAKY

    def items(self, n_ctx, n_q, rng):
        if self.cfg.get("frozen"):
            its = self.frozen_items(n_ctx, n_q, rng)
            ctxs, _, _ = self.frozen_load()
            self._ctx.update({c: r["context"] for c, r in ctxs.items()})
            return its
        import datasets

        os.environ.setdefault("HF_HOME", f"{DATA}/hf_cache")
        d = datasets.load_dataset(self._ds)["train"]
        out = []
        for i, row in enumerate(d):
            if len(out) >= n_ctx:
                break
            cid = f"{self._prefix}-{i}"
            ctx, q = (row["stateful_aime_context"], row["stateful_aime_question"])
            gold = str(row["answer"]).strip()
            if not (ctx and q and gold) or cid in self._exclude:
                continue
            self._ctx[cid] = ctx
            out.append({"ctx_id": cid, "q_id": f"{cid}-q", "question": q, "gold": gold})
        return out

    def context_text(self, ctx_id):
        return self._ctx[ctx_id]

    def grade(self, pred, item):
        return graders.exact_int(pred, item["gold"])
