from __future__ import annotations
import shlex
import json
import os
import re
from .base import Bed, Tool

BROWSE_TOOL = [
    {
        "type": "function",
        "name": "browse",
        "description": "Read-only repository browser. `query` is ONE command:\n  ls <dir>                    list a directory (entries + sizes)\n  read <path> [start [end]]   numbered lines of a file (max 120 lines per call)\n  grep <regex> [<path-prefix>] search source files, file:line: text (max 40 hits)",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    }
]


class RepoBed(Bed):
    SKIP_DIRS = {
        ".git",
        "node_modules",
        ".venv",
        "__pycache__",
        "dist",
        "build",
        ".github",
        ".mypy_cache",
        ".ruff_cache",
    }
    SRC_EXT = {".py", ".md", ".toml", ".cfg", ".txt", ".ini", ".ts", ".js", ".json", ".yaml", ".yml"}
    READ_LINES = 120
    GREP_HITS = 40
    OBS_CHARS = 4000
    call_cap_mult = 6
    reflect_explore = "You cannot see the repository's code directly -- it is far too large. Call the `browse` tool to explore it: `ls <dir>`, `read <path> [start [end]]`, `grep <regex> [<path-prefix>]`."
    reflect_explore_legacy = "You cannot see the repository's code directly -- it is far too large. Call the `browse` tool to explore it: `ls <dir>`, `read <path> [start [end]]`, `grep <regex> [<path-prefix>]`. Trace real call paths in the code rather than guessing from names; read the load-bearing files, not everything. Consolidated reads are cheaper than many small probes: after each result, reason through what it establishes and what it implies about the code's structure BEFORE deciding the next command -- a study that is all queries and no thinking produces notes that are just a pile of filenames."

    def __init__(self, cfg):
        super().__init__(cfg)
        self._trees = {}
        if cfg.get("reflect_extra"):
            self.reflect_explore = self.reflect_explore + " " + cfg["reflect_extra"]
        if cfg.get("artifact_reader"):
            self.artifact_reader = cfg["artifact_reader"]

    def _rootfor(self, ctx_id):
        raise NotImplementedError

    def _rel_files(self, root):
        out = []
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted((d for d in dns if d not in self.SKIP_DIRS))
            for f in sorted(fns):
                if os.path.splitext(f)[1] in self.SRC_EXT:
                    out.append(os.path.relpath(os.path.join(dp, f), root))
        return out

    def _tree_text(self, root, label):
        lines = [f"Repository file tree ({label}; docs/ and tests/ trees elided here but browsable):"]
        rels = [r for r in self._rel_files(root) if r.split("/")[0] not in ("docs", "tests", "test")]
        if len(rels) > 800:
            from collections import Counter

            agg = Counter(("/".join(r.split("/")[:2]) if "/" in r else r for r in rels))
            lines[0] += f"  [{len(rels)} source files -- aggregated by directory; use `ls` to expand]"
            for d, n in sorted(agg.items()):
                lines.append(f"  {d}{('/' if n > 1 or '/' in d else '')} ({n} files)" if n > 1 else f"  {d}")
        else:
            for rel in rels[:2000]:
                try:
                    sz = os.path.getsize(os.path.join(root, rel))
                except OSError:
                    sz = 0
                lines.append(f"  {rel} ({sz:,}B)")
        head = ""
        for cand in ("README.md", "README.rst", "readme.md"):
            p = os.path.join(root, cand)
            if os.path.exists(p):
                head = open(p, errors="replace").read()[:2000]
                break
        return "\n".join(lines) + (f"\n\nREADME head:\n{head}" if head else "")

    def _safe(self, rel, root):
        p = os.path.realpath(os.path.join(root, rel))
        if p != root and (not p.startswith(root + os.sep)):
            raise ValueError(f"path escapes the repository: {rel}")
        return p

    def tools(self):

        def run(ctx_id, query):
            try:
                out = self._exec(query, self._rootfor(ctx_id))
                if len(out) > self.OBS_CHARS:
                    out = (
                        out[: self.OBS_CHARS - 90].rsplit("\n", 1)[0]
                        + "\n... (output cut at the observation cap; narrow the query)"
                    )
                return out
            except Exception as e:
                return f"browse error: {type(e).__name__}: {e}"

        return Tool(BROWSE_TOOL, run)

    def _exec(self, query, root):
        try:
            parts = shlex.split(str(query).strip())
        except ValueError:
            parts = str(query).strip().split()
        if not parts:
            return "browse error: empty command"
        cmd, args = (parts[0], parts[1:])
        flags = re.IGNORECASE if cmd == "grep" and any((a.startswith("-") and "i" in a for a in args)) else 0
        if cmd == "grep":
            args = [a for a in args if not a.startswith("-")]
        if cmd == "ls":
            p = self._safe(args[0] if args else ".", root)
            if not os.path.isdir(p):
                return f"not a directory: {(args[0] if args else '.')}"
            ents = []
            for e in sorted(os.listdir(p)):
                if e in self.SKIP_DIRS:
                    continue
                fp = os.path.join(p, e)
                ents.append(f"{e}/" if os.path.isdir(fp) else f"{e} ({os.path.getsize(fp):,}B)")
            return "\n".join(ents) or "(empty)"
        if cmd == "read":
            if not args:
                return "usage: read <path> [start [end]]"
            p = self._safe(args[0], root)
            if not os.path.isfile(p):
                return f"not a file: {args[0]}"
            start = max(1, int(args[1])) if len(args) > 1 else 1
            end = int(args[2]) if len(args) > 2 else start + self.READ_LINES - 1
            end = min(end, start + self.READ_LINES - 1)
            lines = open(p, errors="replace").read().splitlines()
            if start > len(lines):
                return f"start {start} is past the end: {args[0]} has {len(lines)} lines"
            seg = lines[start - 1 : end]
            body = "\n".join((f"{start + i}\t{l}" for i, l in enumerate(seg)))
            if len(body) > self.OBS_CHARS - 80:
                body = (
                    body[: self.OBS_CHARS - 80].rsplit("\n", 1)[0]
                    + "\n... (output cut at the observation cap; narrow the range)"
                )
            return body + (f"\n... ({len(lines)} lines total)" if end < len(lines) else "")
        if cmd == "grep":
            if not args:
                return "usage: grep <regex> [<path-prefix>]"
            pat = re.compile(args[0], flags)
            prefix = args[1] if len(args) > 1 else ""
            hits = []
            for rel in self._rel_files(root):
                if not rel.startswith(prefix):
                    continue
                fp = os.path.join(root, rel)
                if os.path.getsize(fp) > 2000000:
                    continue
                try:
                    for i, l in enumerate(open(fp, errors="replace"), 1):
                        if pat.search(l):
                            hits.append(f"{rel}:{i}: {l.rstrip()[:200]}")
                            if len(hits) >= self.GREP_HITS:
                                return "\n".join(hits) + "\n... (hit cap)"
                except OSError:
                    continue
            return "\n".join(hits) or "(no matches)"
        return f"browse error: unknown command {cmd!r} (ls|read|grep)"

    JUDGE_SYS = None

    def _judge_user(self, item, answer):
        raise NotImplementedError

    def _judge(self, item, answer):
        user = self._judge_user(item, answer)
        last = None
        for attempt in range(3):
            r = self.run.transport.chat(
                system=self.JUDGE_SYS,
                messages=[{"role": "user", "content": user}],
                max_tokens=int(6000 * (attempt + 1) * float(os.environ.get("JUDGE_TOK_SCALE", 1))),
                effort="medium",
                temperature=0,
                ledger=self.judge_ledger,
                tag=f"judge:{item['q_id']}",
            )
            last = r
            if not r["ok"]:
                continue
            m = re.search("\\{.*\\}", r["text"] or "", re.S)
            if not m:
                continue
            try:
                v = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(v, dict):
                continue
            if not all((c["claim_id"] in v for c in item["rubric"])):
                continue
            if attempt < 2 and (not all((isinstance(v[c["claim_id"]], dict) for c in item["rubric"]))):
                continue
            return v
        raise RuntimeError(
            f"rubric judge failed for {item['q_id']}: ok={last and last['ok']} err={last and last.get('error')}"
        )

    @staticmethod
    def _claim(v, cid):
        x = v.get(cid)
        if isinstance(x, dict):
            return x
        if isinstance(x, bool):
            return {"met": x, "why": "(judge returned a bare boolean)"}
        if isinstance(x, str):
            return {"met": x.strip().lower() in ("yes", "true", "met", "y", "1", "pass"), "why": x[:300]}
        return {}

    def grade(self, pred, item):
        from ..core.solve import is_tool_syntax_answer

        if is_tool_syntax_answer(pred):
            return (
                0.0,
                json.dumps({"protocol": "rubric", "tool_syntax_answer": True, "score": 0.0, "core_pass": False}),
            )
        v = self._judge(item, pred)
        met = lambda c: bool(self._claim(v, c["claim_id"]).get("met"))
        tot = sum((c["weight"] for c in item["rubric"])) or 1
        score = sum((c["weight"] for c in item["rubric"] if met(c))) / tot
        core = all((met(c) for c in item["rubric"] if c["claim_type"] == "core"))
        if self.run.core_gate and (not core):
            score = 0.0
        why = {c["claim_id"]: str(self._claim(v, c["claim_id"]).get("why"))[:300] for c in item["rubric"]}
        return (
            score,
            json.dumps(
                {
                    "claims": {c["claim_id"]: met(c) for c in item["rubric"]},
                    "why": why,
                    "core_gated": int(core and score > 0),
                }
            ),
        )


class Studybench(RepoBed):
    name = "studybench_closed"
    asymmetric = True
    default_frozen = "proactive/benchmarks/studybench/v1"
    solver_tool = False
    answer_format = (
        "Answer format: a self-contained, runnable solution -- the complete code itself, not a description of it."
    )
    answer_fences = True
    JUDGE_SYS = 'You grade a candidate answer to an expert question about a code repository, against a rubric of weighted claims.\nFor EACH claim, decide met=true only if the candidate states the claim\'s key content -- paraphrase is fine, extra material is fine, but a claim that names a specific decoy as disqualifying is NOT met if the candidate asserts that decoy. Missing or contradicted key content means met=false.\nOutput ONLY a JSON object mapping every claim_id to {"why": "<one sentence>", "met": true|false}.'

    def __init__(self, cfg):
        super().__init__(cfg)
        self._cfgname = cfg.get("config", "dspy")
        self._data = cfg.get("data", "data/studybench")
        self._root = os.path.realpath(f"{self._data}/corpus/{self._cfgname}")
        self.subject = f"You are answering a question about the {self._cfgname} software repository. You cannot open the repository; reason from the file tree and the memory block provided."

    def _rootfor(self, ctx_id):
        return self._root

    def items(self, n_ctx, n_q, rng):
        _, qs, _ = self.frozen_load(verify_env=self.cfg.get("verify_env", True))
        rows = [q for q in qs if q["ctx_id"] == self._cfgname][:n_q]
        return [
            {
                "ctx_id": self._cfgname,
                "q_id": q["q_id"],
                "question": q["question"],
                "gold": q["gold"],
                **(q.get("meta") or {}),
            }
            for q in rows
        ]

    def context_text(self, ctx_id):
        if ctx_id not in self._trees:
            self._trees[ctx_id] = self._tree_text(self._root, f"{self._cfgname}, pinned checkout")
        return self._trees[ctx_id]

    artifact_reader = "That agent must answer expert questions about this repository. It has only the repository's bare file tree and CANNOT open any file, so a pointer without the fact it points to is worthless: state the fact, then the path.\\n\\nOrganise the notes into exactly these four sections:\\n1. REPO MAP -- what lives where: each major package/directory and its role, one line each.\\n2. MECHANICS -- the cross-file mechanisms you actually traced: call paths, registration/dispatch chains, state flow, with the exact class/function names and file paths involved.\\n3. API INDEX -- signatures and behaviours of the load-bearing classes/functions you read, exact names.\\n4. TRAPS -- surprising behaviours, naming traps, plausible wrong assumptions you ruled out."

    def _judge_user(self, item, answer):
        claims = "\n\n".join(
            (f"[{c['claim_id']}] (weight {c['weight']}, {c['claim_type']})\n{c['statement']}" for c in item["rubric"])
        )
        ev = item.get("evidence")
        ev_blk = (
            f"\n\nEvidence from the repository (ground truth support for the claims):\n{json.dumps(ev)}" if ev else ""
        )
        gold = item.get("gold")
        gold_blk = f"\n\nReference answer (ground truth):\n{str(gold)[:14000]}" if gold else ""
        return f"Question:\n{item['question']}\n\nRubric claims:\n{claims}{ev_blk}{gold_blk}\n\nCandidate answer:\n{answer or '(no answer)'}"


class StudybenchOpen(Studybench):
    name = "studybench"
    asymmetric = False
    solver_tool = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.subject = f"You are answering a question about the {self._cfgname} software repository. Use the `browse` tool to read the repository as needed: `ls <dir>`, `read <path> [start [end]]`, `grep <regex> [<path-prefix>]`."

    artifact_reader = "That agent must answer expert questions about this repository. It has the repository's file tree and CAN browse the repository itself, but doing so costs it time it could spend reasoning, and it has not seen anything you have seen. Notes that let it go straight to the right file are worth more than notes it could cheaply rediscover."


class SweqaPro(RepoBed):
    name = "sweqa_pro_closed"
    asymmetric = True
    solver_tool = False
    default_frozen = "proactive/benchmarks/sweqa_pro/v1"
    answer_format = "Answer format: the final answer's content only. NO code blocks or copied code. Cite evidence only using file paths relative to the repository root, in the format <relative_path>: line <start>-<end>, e.g. responses/__init__.py: line 1-10."
    DIMS = ("correctness", "completeness", "relevance", "clarity", "reasoning_quality")
    JUDGE_SYS = 'You evaluate a candidate answer to an expert question about a code repository. The REFERENCE ANSWER is ground truth.\nScore the candidate on five dimensions, each an integer from 1 (very poor) to 10 (excellent):\n- correctness: factual agreement with the reference answer;\n- completeness: coverage of the reference answer\'s key content;\n- relevance: stays on the question asked, no padding;\n- clarity: coherent, well-organized, precise prose;\n- reasoning_quality: sound technical reasoning grounded in the repository\'s actual structure.\nOutput ONLY a JSON object: {"correctness": n, "completeness": n, "relevance": n, "clarity": n, "reasoning_quality": n}.'

    def __init__(self, cfg):
        super().__init__(cfg)
        self._data = cfg.get("data", "data/sweqa_pro")
        self._chains = list(cfg.get("chains", []))
        if not self._chains:
            raise SystemExit(f"{self.name}: bed_cfg.chains is REQUIRED (pinned repository ids; meta records them)")
        self.subject = "You are answering a question about the software repository shown in the user turn. You cannot open the repository; reason from the file tree and the memory block provided."

    def _rootfor(self, ctx_id):
        root = os.path.realpath(f"{self._data}/corpus/{ctx_id}")
        if not os.path.isdir(root):
            raise ValueError(f"no corpus checkout for {ctx_id}")
        return root

    def context_text(self, ctx_id):
        if ctx_id not in self._trees:
            self._trees[ctx_id] = self._tree_text(
                self._rootfor(ctx_id), f"{ctx_id}, checkout at the chain's base commit"
            )
        return self._trees[ctx_id]

    def items(self, n_ctx, n_q, rng):
        want = self._chains[:n_ctx]
        missing = [c for c in want if not os.path.isdir(f"{self._data}/corpus/{c}")]
        if missing:
            raise SystemExit(f"{self.name}: no corpus for {missing}")
        _, qs, _ = self.frozen_load(verify_env=self.cfg.get("verify_env", True))
        out = []
        for cid in want:
            for q in [r for r in qs if r["ctx_id"] == cid][:n_q]:
                out.append(
                    {
                        "ctx_id": cid,
                        "q_id": q["q_id"],
                        "question": q["question"],
                        "gold": q["gold"],
                        "qa_type": (q.get("meta") or {}).get("qa_type"),
                    }
                )
        return out

    artifact_reader = "That agent must answer expert questions about this repository. It has only the repository's bare file tree and CANNOT open any file, so a pointer without the fact it points to is worthless: state the fact, then the path."

    def _judge_user(self, item, answer):
        return f"Question:\n{item['question']}\n\nReference answer (ground truth):\n{item['gold'][:14000]}\n\nCandidate answer:\n{answer or '(no answer)'}"

    def _judge_dims(self, item, user, npass):
        last = None
        for attempt in range(3):
            r = self.run.transport.chat(
                system=self.JUDGE_SYS,
                messages=[{"role": "user", "content": user}],
                max_tokens=int(12000 * (attempt + 1) * float(os.environ.get("JUDGE_TOK_SCALE", 1))),
                effort="medium" if attempt < 2 else None,
                temperature=0,
                ledger=self.judge_ledger,
                tag=f"judge:{item['q_id']}:p{npass}",
            )
            last = r
            if not r["ok"]:
                continue
            m = re.search("\\{.*\\}", r["text"] or "", re.S)
            if not m:
                continue
            try:
                v = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            try:
                scores = {d: int(v[d]) for d in self.DIMS}
            except (KeyError, TypeError, ValueError):
                continue
            if all((1 <= s <= 10 for s in scores.values())):
                return scores
        raise RuntimeError(
            f"dims judge failed for {item['q_id']} pass {npass}: ok={last and last['ok']} err={last and last.get('error')}"
        )

    def grade(self, pred, item):
        from ..core.solve import is_tool_syntax_answer

        if is_tool_syntax_answer(pred):
            return (0.0, json.dumps({"protocol": "sweqa_paper_5dim_x3", "tool_syntax_answer": True, "total_5_50": 5}))
        user = self._judge_user(item, pred)
        passes = [self._judge_dims(item, user, p) for p in range(3)]
        total = sum((sum(p.values()) for p in passes)) / 3.0
        return (
            (total - 5) / 45.0,
            json.dumps({"protocol": "sweqa_paper_5dim_x3", "total_5_50": round(total, 2), "passes": passes}),
        )


class SweqaProOpen(SweqaPro):
    name = "sweqa_pro"
    asymmetric = False
    solver_tool = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.subject = "You are answering a question about the software repository shown in the user turn. Use the `browse` tool to read the repository as needed: `ls <dir>`, `read <path> [start [end]]`, `grep <regex> [<path-prefix>]`."

    artifact_reader = "That agent must answer expert questions about this repository. It has the repository's file tree and CAN browse the repository itself, but doing so costs it time it could spend reasoning, and it has not seen anything you have seen. Notes that let it go straight to the right file are worth more than notes it could cheaply rediscover."
