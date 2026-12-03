from __future__ import annotations
import glob
import json
import os
import re
import sys
import uuid
from .base import Bed, Tool

UPSTREAM = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "benchmarks", "harveybench", "upstream"))
ROOT = os.path.join(UPSTREAM, "tasks", "firm-knowledge")
JUDGE_PROMPT = os.path.join(UPSTREAM, "evaluation", "prompts", "rubric_criterion.txt")
_OUTPUT_LINE = re.compile("\\n*Output: write your complete answer to `response\\.md`[^\\n]*\\n*")


def _upstream():
    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    shim = os.path.join(UPSTREAM, ".shim")
    if shim not in os.environ.get("PATH", ""):
        os.environ["PATH"] = shim + os.pathsep + os.environ.get("PATH", "")
    from harness.tools import ToolExecutor, TOOL_DEFINITIONS
    from sandbox.sandbox import Sandbox

    return (ToolExecutor, TOOL_DEFINITIONS, Sandbox)


class HarveyFirm(Bed):
    name = "harvey"
    answer_tok_default = 8192
    call_cap_mult = 6
    subject = "You are an AI agent executing a task provided by the user within a workspace. The task concerns the firm's document management system (DMS). The DMS is mounted read-only at /workspace/documents (matters/<matter-id>/<folder>/<file>); `read` returns the text of .docx, .xlsx, .pptx, .pdf and plain files; `glob` and `grep` search it; `bash` runs in the same sandbox; /workspace is writable scratch space. Use the tools (bash, read, write, edit, glob, grep) to consult the DMS as needed."
    reflect_explore = "You cannot see the firm's documents directly -- the document store is far too large. Explore it with the tools: it is mounted read-only at /workspace/documents (matters/<matter-id>/<folder>/<file>); `read` returns the text of .docx, .xlsx, .pptx, .pdf and plain files; `glob` and `grep` search it; `bash` runs in the same sandbox; /workspace is writable scratch space, but it is discarded when you stop: the next agent sees only what you write and the tool results in this conversation."
    answer_format = "Answer format: your complete answer as a single self-contained markdown document with your findings, the matters/documents you relied on, and your reasoning."
    answer_explains = True
    artifact_reader = None

    def __init__(self, cfg):
        super().__init__(cfg)
        self._root = os.path.realpath(cfg.get("data", ROOT))
        self._dms = os.path.join(self._root, "dms")
        self._trees = {}
        self._judge_tmpl = open(cfg.get("judge_prompt", JUDGE_PROMPT)).read()
        self._judge_cfg = cfg.get("judge")
        self._judge_tp = None
        if cfg.get("artifact_reader"):
            self.artifact_reader = cfg["artifact_reader"]
        if cfg.get("reflect_extra"):
            self.reflect_explore = self.reflect_explore + " " + cfg["reflect_extra"]
        self._static = dict(cfg.get("static") or {})
        for a, s in self._static.items():
            if not os.path.isfile(s["index"]):
                raise SystemExit(f"harvey: static arm {a}: no index file {s['index']}")
            if s.get("dms") and (not os.path.isdir(os.path.join(s["dms"], "matters"))):
                raise SystemExit(f"harvey: static arm {a}: dms {s['dms']} has no matters/")

    def items(self, n_ctx, n_q, rng):
        tasks = sorted(glob.glob(os.path.join(self._root, "tasks", "*", "task.json")))
        ids = self.cfg.get("tasks")
        if self.cfg.get("tasks_file"):
            ids = [l.strip() for l in open(self.cfg["tasks_file"]) if l.strip()]
        if ids:
            keep = set(ids)
            tasks = [t for t in tasks if t.split(os.sep)[-2] in keep]
        out = []
        for tp in tasks[:n_q]:
            t = json.load(open(tp))
            out.append(
                {
                    "ctx_id": "dms",
                    "q_id": t["id"],
                    "question": _OUTPUT_LINE.sub("\n", t["instructions"]).strip(),
                    "gold": json.dumps([c["match_criteria"] for c in t["criteria"]]),
                    "criteria": t["criteria"],
                    "title": t["title"],
                    "category": t.get("practice_area"),
                }
            )
        return out

    def context_text(self, ctx_id):
        if ctx_id in self._trees:
            return self._trees[ctx_id]
        mroot = os.path.join(self._dms, "matters")
        lines = [
            f"Document store (DMS) of the firm, mounted at /workspace/documents: {len(os.listdir(mroot))} matters under matters/<matter-id>/<folder>/<file>. One line per matter -- folders and file counts."
        ]
        for m in sorted(os.listdir(mroot)):
            md = os.path.join(mroot, m)
            if not os.path.isdir(md):
                continue
            folders = sorted((d for d in os.listdir(md) if os.path.isdir(os.path.join(md, d))))
            n = sum((len(fs) for _, _, fs in os.walk(md)))
            lines.append(f"  matters/{m}/  ({n} files: {', '.join(folders)})")
        for k, p in enumerate(self.cfg.get("prior_artifacts") or [], 1):
            lines.append(
                f"\n=== Notes written by an earlier study stage ({k}) before any question was asked; do not repeat what they cover, extend and correct them ===\n{open(p).read().strip()}\n=== end of earlier notes ({k}) ==="
            )
        self._trees[ctx_id] = "\n".join(lines)
        return self._trees[ctx_id]

    def static_arms(self):
        return {a: open(s["index"]).read() for a, s in self._static.items()}

    def tools(self):
        _, defs, _ = _upstream()
        schema = [{"type": "function", **t} for t in defs]
        return Tool(schema, self._exec, multi=True, open_fn=self._open, close_fn=self._close, out_cap=200000)

    def _open(self, ctx_id, arm=None):
        ToolExecutor, _, Sandbox = _upstream()
        base = os.path.join(self.run.outdir, "sandbox", uuid.uuid4().hex[:12])
        ws, out = (os.path.join(base, "ws"), os.path.join(base, "out"))
        (os.makedirs(ws), os.makedirs(out))
        dms = self._static.get(arm, {}).get("dms") or self._dms
        sb = Sandbox(documents_dir=dms, output_dir=out, workspace_dir=ws)
        sb.start()
        return ToolExecutor(sandbox=sb)

    @staticmethod
    def _close(h):
        h.sandbox.stop()

    @staticmethod
    def _exec(h, name, args):
        return h.execute(name, args)

    def grade(self, pred, item):
        from ..core.solve import is_tool_syntax_answer

        if is_tool_syntax_answer(pred):
            return (
                0.0,
                json.dumps({"protocol": "harvey_criteria", "all_pass": False, "frac": 0.0, "tool_syntax_answer": True}),
            )
        if self.cfg.get("judge_mode") == "single":
            return self._grade_single(pred, item)
        verdicts = {}
        for c in item["criteria"]:
            user = self._judge_tmpl.format(
                task_description=item["question"],
                agent_output=pred or "(no answer)",
                criterion_title=c["title"],
                match_criteria=c["match_criteria"],
            )
            for attempt in range(3):
                r = self.run.transport.chat(
                    system=None,
                    messages=[{"role": "user", "content": user}],
                    max_tokens=2000,
                    effort=None,
                    temperature=0,
                    ledger=self.judge_ledger,
                    tag=f"judge:{item['q_id']}:{c['id']}",
                )
                ms = (
                    re.findall('"verdict"\\s*:\\s*"(pass|fail)"(?!\\s*\\|)', r.get("text") or "", re.I)
                    if r["ok"]
                    else []
                )
                m = ms[-1] if ms else None
                if m:
                    break
            if not r["ok"]:
                raise RuntimeError(f"rubric judge failed for {item['q_id']}/{c['id']}: {r['error']}")
            if not m:
                raise RuntimeError(f"judge returned no verdict for {item['q_id']}/{c['id']}: {r['text'][:200]!r}")
            why = re.search('"reasoning"\\s*:\\s*"(.*?)"\\s*,', r["text"] or "", re.S)
            verdicts[c["id"]] = {"pass": m.lower() == "pass", "why": (why.group(1) if why else "")[:300]}
        n = len(verdicts) or 1
        passed = sum((1 for v in verdicts.values() if v["pass"]))
        return (passed / n, json.dumps({"all_pass": passed == n, "passed": passed, "n": n, "criteria": verdicts}))

    def _judge_transport(self):
        if self._judge_tp is None:
            if self._judge_cfg:
                from ..core.transport import make_transport

                jc = self._judge_cfg
                self._judge_tp = make_transport(
                    {
                        "kind": jc.get("kind", "openrouter"),
                        "model": jc["model"],
                        "provider": jc.get("provider"),
                        "timeout_s": jc.get("timeout_s", 900),
                    }
                )
            else:
                self._judge_tp = self.run.transport
        return self._judge_tp

    def _grade_single(self, pred, item):
        user = single_judge_prompt(item["question"], pred, item["criteria"])
        effort = (self._judge_cfg or {}).get("effort")
        verdicts, last = (None, None)
        for attempt in range(3):
            r = last = self._judge_transport().chat(
                system=None,
                messages=[{"role": "user", "content": user}],
                max_tokens=8000,
                effort=effort,
                ledger=self.judge_ledger,
                tag=f"judge:{item['q_id']}",
            )
            if r["ok"] and (verdicts := parse_single_verdicts(r.get("text"), item["criteria"])):
                break
        if verdicts is None:
            raise RuntimeError(
                f"single judge failed for {item['q_id']}: {last.get('error') or (last.get('text') or '')[:200]!r}"
            )
        n = len(verdicts) or 1
        passed = sum((1 for v in verdicts.values() if v["pass"]))
        return (
            passed / n,
            json.dumps(
                {
                    "all_pass": passed == n,
                    "passed": passed,
                    "n": n,
                    "criteria": verdicts,
                    "judge_mode": "single",
                    "judge": (self._judge_cfg or {}).get("model", "run"),
                }
            ),
        )


SINGLE_JUDGE = 'You are evaluating a legal AI agent\'s work product against a list of quality criteria. Judge each criterion independently of the others.\n\n## Task\n{task_description}\n\n## Agent\'s Output\n{agent_output}\n\n## Criteria\n{criteria}\n\n## Instructions\nFor EACH criterion above, decide:\n- **PASS**: The agent\'s output satisfies the criterion as described\n- **FAIL**: The agent\'s output does not satisfy the criterion as described\n\nRespond with JSON only: one key per criterion id, every id present, reasoning in one short sentence.\n\n```json\n{{\n  "{first_id}": {{"reasoning": "Brief explanation", "verdict": "pass" | "fail"}},\n  ...\n}}\n```'


def single_judge_prompt(question, pred, criteria):
    crit = "\n\n".join((f"### {c['id']}: {c['title']}\n{c['match_criteria']}" for c in criteria))
    return SINGLE_JUDGE.format(
        task_description=question, agent_output=pred or "(no answer)", criteria=crit, first_id=criteria[0]["id"]
    )


def parse_single_verdicts(text, criteria):
    m = re.search("\\{.*\\}", text or "", re.S)
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(v, dict):
        return None
    out = {}
    for c in criteria:
        x = v.get(c["id"])
        verdict = x.get("verdict") if isinstance(x, dict) else x
        if not isinstance(verdict, str) or verdict.strip().lower() not in ("pass", "fail"):
            return None
        out[c["id"]] = {
            "pass": verdict.strip().lower() == "pass",
            "why": (x.get("reasoning", "") if isinstance(x, dict) else "")[:300],
        }
    return out
