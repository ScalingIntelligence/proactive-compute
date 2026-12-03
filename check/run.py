#!/usr/bin/env python3
"""Recompute the paper's numbers from the shipped data in results/ and print PASS or FAIL per number.
No API key or GPU. Needs numpy. Run from anywhere:  python3 check/run.py"""

import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
out, npass, nfail = {}, 0, 0


def run(key, cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    out[key] = (p.stdout + p.stderr, p.returncode)


def has(label, key, pat):
    global npass, nfail
    text, rc = out[key]
    if rc == 0 and re.search(pat, text, re.M):
        print(f"PASS  {label}")
        npass += 1
    else:
        print(f"FAIL  {label}\n        expected /{pat}/ in the output of: {key} (exit code {rc})")
        for l in text.strip().splitlines()[-3:]:
            print("        " + l)
        nfail += 1


def eq(label, got, want):
    """PASS when the value recomputed from results/ (formatted with the paper's rounding) equals the paper's printed value."""
    global npass, nfail
    if got == want:
        print(f"PASS  {label}")
        npass += 1
    else:
        print(f"FAIL  {label}\n        paper: {want}\n        data:  {got}")
        nfail += 1


import csv
import numpy as np

# --- offline headline numbers (Abstract, Sec. 1, Fig. teaser, Sec. 4.1, Sec. 7.1): DeepSeek-V4-Flash seed means, seeds 0-2
SM = list(csv.DictReader(open(os.path.join(ROOT, "results", "offline", "deepseek_seed_means.csv"))))
TS = [64, 256, 1024, 4096, 16384, 32768, 65536]


def sm(model, bed, arm, T, col="acc"):
    """Mean over the 3 seeds of the seed-mean rows (the teaser figure builder's rule)."""
    v = [float(r[col]) for r in SM if (r["model"], r["bed"], r["arm"], int(r["T"])) == (model, bed, arm, T)]
    return sum(v) / len(v) if len(v) == 3 else float("nan")


def t_match(bed):
    """(128k study's accuracy at T=64, T at which no study first reaches it), log2-linear interpolation between grid T."""
    nv, y = [sm("deepseek", bed, "none", T) for T in TS], sm("deepseek", bed, "d131072", 64)
    i = next((i for i in range(1, len(TS)) if nv[i] >= y), None)
    if i is None:
        return y, float("nan")
    return y, 2 ** (np.log2(TS[i - 1]) + (y - nv[i - 1]) / (nv[i] - nv[i - 1]) * (np.log2(TS[i]) - np.log2(TS[i - 1])))


y, tc = t_match("sweqa_pro")
eq(
    "Sec. 1 / Fig. teaser left: on SWE-QA-Pro a 128k study scores 74% at T=64, which no study needs ~950 tokens (15x larger) to reach",
    f"{y * 100:.0f}% ~{round(tc / 50) * 50:.0f} {tc / 64:.0f}x",
    "74% ~950 15x",
)
eq("Abstract / Sec. 4.1: ... and 7x on StudyBench", f"{t_match('studybench')[1] / 64:.0f}x", "7x")
aime = [sm("deepseek", b, a, 64) for b in ("aime24", "aime25", "aime26") for a in ("none", "d131072")]
eq(
    "Sec. 4.1: on AIME at T=64 the solver scores about 0% without a study and 76-82% after a 128k study (AIME 2024/2025/2026)",
    f"{max(aime[0::2]) * 100:.0f}% / {min(aime[1::2]) * 100:.0f}-{max(aime[1::2]) * 100:.0f}%",
    "0% / 76-82%",
)
tcr = {
    b: sm("deepseek_30task", b, "none", 65536, "tool_calls") / sm("deepseek_30task", b, "d131072", 65536, "tool_calls")
    for b in ("studybench", "sweqa_pro")
}
eq(
    "Sec. 7.1 / Fig. tool_calls_at_test_time left: at T=64k a 128k study cuts tool calls about 10x on StudyBench and 4x on SWE-QA-Pro",
    f"{tcr['studybench']:.0f}x {tcr['sweqa_pro']:.0f}x",
    "10x 4x",
)
da = max(
    abs(sm("deepseek_30task", b, "d131072", 65536) - sm("deepseek_30task", b, "none", 65536))
    for b in ("studybench", "sweqa_pro", "harvey")
)
eq("Sec. 7.1: ... while accuracy changes by at most 0.03", f"{da:.2f}", "0.03")

# --- every offline model (App. offline-setup, App. models, App. grids): results/offline/<model>_seed_means.csv
MODELS = [
    ("DeepSeek-V4-Flash", "deepseek", "deepseek"),
    ("Qwen3.8-27B", "qwen", "Qwen/Qwen3.8-27B"),
    ("Muse Spark Open", "spark", "meta-models/Muse-Spark-Open"),
    ("gpt-5.6-luna", "luna", "gpt-5.6-luna"),
]
BEDS = [
    "aime24",
    "aime25",
    "aime26",
    "hmmt",
    "arc",
    "mir",
    "studybench",
    "sweqa_pro",
    "harvey",
]  # order of the figures and Table contexts
ALL = {}
for _, f, m in MODELS:
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "offline", f"{f}_seed_means.csv"))):
        if r["model"] == m:
            ALL[(m, r["bed"], int(r["P"]), int(r["T"]), r["seed"])] = r


def gain128(m, b):
    """E(128k) - E(0) in pp, the appendix gain figures' rule: per seed, E = trapezoid of accuracy over log2 T on the T grid
    the model has (T <= 16k for gpt-5.6-luna), divided by the log2 T range; then the mean over seeds of E(P) - E(0)."""
    Tb = sorted({k[3] for k in ALL if k[:2] == (m, b)})
    x = np.log2(Tb)

    def E(P):
        return {
            s: sum(
                (float(ALL[(m, b, P, Tb[i], s)]["acc"]) + float(ALL[(m, b, P, Tb[i + 1], s)]["acc"]))
                / 2
                * (x[i + 1] - x[i])
                for i in range(len(Tb) - 1)
            )
            / (x[-1] - x[0])
            for s in "012"
            if all((m, b, P, T, s) in ALL for T in Tb)
        }

    e, e0 = E(131072), E(0)
    return np.mean([100 * (e[s] - e0[s]) for s in e if s in e0])


GAIN = {
    "deepseek": "39 51 39 27 17 14 7 8 10",
    "qwen": "36 48 39 26 14 17 22 9 6",
    "luna": "39 51 48 30 20 17 10 10 14",
    "spark": "5 14 12 5 15 2 -1 6 3",
}  # printed "+N% at 128k" labels, bed order above
FIG = {
    "deepseek": "Fig. gain-deepseek",
    "qwen": "Fig. headline-qwen / gain-qwen",
    "luna": "Fig. headline-luna / gain-luna",
    "spark": "Fig. headline-spark / gain-spark",
}
for name, f, m in MODELS:
    eq(
        f"{FIG[f]}: {name} efficiency gain E(128k)-E(0) in pp per benchmark (AIME 24/25/26, HMMT, ARC, MIR, StudyBench, SWE-QA-Pro, Harvey)",
        " ".join(f"{gain128(m, b):.0f}" for b in BEDS),
        GAIN[f],
    )
used = lambda m, b: "/".join(sorted({r["n_items"] for k, r in ALL.items() if k[:2] == (m, b)})) or "?"
eq(
    "Table contexts: tasks used DS / Qwen / Spark / luna per benchmark (AIME 24/25/26, HMMT, ARC, MIR, StudyBench, SWE-QA-Pro, Harvey)",
    "; ".join(" / ".join(used(m, b) for _, _, m in MODELS) for b in BEDS),
    "26 / 26 / 26 / 26; 26 / 26 / 26 / 26; 22 / 22 / 22 / 22; 75 / 75 / 75 / 28; 400 / 400 / 400 / 30; 150 / 149 / 150 / 30; "
    "50 / 36 / 50 / 30; 140 / 130 / 140 / 30; 119 / 80 / 109 / 28",
)
eq(
    "App. offline-setup: every model runs 3 seeds; P from 0 to 128k (9 values); T to 64k, to 16k for gpt-5.6-luna",
    "; ".join(
        f"{len({k[4] for k in ALL if k[0] == m})} seeds, {len({k[2] for k in ALL if k[0] == m})} P, T max {max(k[3] for k in ALL if k[0] == m)}"
        for _, _, m in MODELS
    ),
    "; ".join(["3 seeds, 9 P, T max 65536"] * 3 + ["3 seeds, 9 P, T max 16384"]),
)

# --- online (Sec. 5): DeepSeek-V4-Flash, 8 tasks, 32 seeds per task and arm
OD = os.path.join(ROOT, "check", "online")
for k, s in [("st", "time_shares.py"), ("sh", "share_median_human.py")]:
    run(k, [PY, s], cwd=OD)
has(
    "Sec. 1 / Sec. 5.1 / Fig. 1 right / Fig. onlinemain: half of the 16k agent's sessions beat the median human at 24 min",
    "sh",
    r"^DeepSeek\S* proactive_16k n/task \[32\] .* 50% at 24\.0",
)
has(
    "Sec. 1 / Sec. 5.1: ... against 49 min for the reactive agent",
    "sh",
    r"^DeepSeek\S* reactive n/task \[32\] .* 50% at 49\.0",
)
t50 = {(m, a): float(v) for m, a, v in re.findall(r"^(\S+) (\w+) n/task .* 50% at ([\d.]+)", out["sh"][0], re.M)}
r = [t50[(m, "reactive")] / t50[(m, "proactive_16k")] for m in sorted({m for m, _ in t50})] if out["sh"][1] == 0 else []
eq(
    "Abstract / Sec. 5.1: across three models the 16k agent reaches 50% 1.6-2.0x sooner",
    f"{len(r)} models, {min(r):.1f}-{max(r):.1f}x" if r else "?",
    "3 models, 1.6-2.0x",
)
from importlib import util as _u

sp = _u.spec_from_file_location("oc", os.path.join(OD, "online_common.py"))
oc = _u.module_from_spec(sp)
sp.loader.exec_module(oc)
DS = [r for r in oc.sessions() if r["model"] == oc.DEEPSEEK]
cells = {}
for r in DS:
    cells[(r["task"], r["arm"])] = cells.get((r["task"], r["arm"]), 0) + 1
ARMS = ["reactive", "proactive_1k", "proactive_4k", "proactive_16k"]
eq(
    "Sec. 3 / Fig. onlinemain caption: 8 tasks, 32 seeds per task for every arm",
    f"{len({k[0] for k in cells})} tasks, arms {sorted({k[1] for k in cells}) == sorted(ARMS)}, seeds/cell {sorted(set(cells.values()))}",
    "8 tasks, arms True, seeds/cell [32]",
)
tk = lambda a, t: np.mean(
    [np.mean([np.cumsum(r["tok_min"])[t] for r in DS if r["task"] == k and r["arm"] == a]) for k in oc.TASKS]
)
eq(
    "Sec. 5.1: until half of its sessions beat the median human, the 16k agent generates about 1.7x the reactive agent's tokens",
    f"{np.floor(tk('proactive_16k', 24) / tk('reactive', 49) * 10) / 10:.1f}x",
    "1.7x",
)  # "about 1.7x": truncated to one decimal (exact 1.76x)
fv, nn = {}, {}
for r in DS:
    nn[r["arm"]] = nn.get(r["arm"], 0) + 1
    ts = [t for t, s_, st in r["snaps"] if st == "ok" and s_ is not None and t <= 120]
    if ts:
        fv.setdefault(r["arm"], []).append(min(ts))
eq(
    "Sec. 5.1: median minute of the first valid submission, 16k agent and reactive agent (seeds that submit one)",
    f"{np.median(fv['proactive_16k']):.0f} {np.median(fv['reactive']):.0f}",
    "11 25",
)
w = [x[3] for r in DS if r["arm"] == "proactive_16k" for x in r["waits"] if x[3] is not None]
eq("Sec. 5.2: a background command runs for 7.5 minutes on average (16k agent)", f"{np.mean(w) / 60:.1f}", "7.5")
st = out["st"][0]
ex = dict(re.findall(r"^  (\w+): [\d.]+-[\d.]+, mean ([\d.]+)", st, re.M))
eq(
    "Sec. 1 / Sec. 5.2: generating for 7% of the session when reactive, 26% at 16k (exact call time)",
    f"{float(ex.get('reactive', 'nan')):.0f}% {float(ex.get('proactive_16k', 'nan')):.0f}%",
    "7% 26%",
)
bn = {a: sum(map(float, m.split()[:2])) for a, m in re.findall(r"^(\w+) min .* mean \[\s*([\d.\s]+)\]", st, re.M)}
eq(
    "Fig. onlineutil caption: 6 s binned generation share 32% at 16k, 10% reactive",
    f"{bn.get('proactive_16k', 0):.0f}% {bn.get('reactive', 0):.0f}%",
    "32% 10%",
)
# Tables onlinemodels / onlineci, the rows the shipped sessions cover (DeepSeek: 4 agents; Qwen3.8-27B and Muse Spark Open: reactive and 16k)
ALLS = {}
for r in oc.sessions():
    ALLS.setdefault((r["model"].split("/")[1], r["arm"]), []).append(r)
sh2 = {
    (m, a): (float(s2), float(t))
    for m, a, s2, t in re.findall(r"^(\S+) (\w+) n/task .* 120min ([\d.]+) 50% at ([\d.]+)", out["sh"][0], re.M)
}
for mk, name, want in [
    (
        "DeepSeek-V4-Flash-0731",
        "DeepSeek-V4-Flash",
        "reactive 65k 49 min 0.79; 1k 7.2/4.1 min 87k 36 min 0.83; 4k 7.1/3.6 min 143k 31 min 0.89; 16k 7.5/3.4 min 229k 24 min 0.90",
    ),
    ("Qwen3.8-27B", "Qwen3.8-27B", "reactive 60k 109 min 0.52; 16k 6.5/2.8 min 129k 54 min 0.71"),
    ("Muse-Spark-Open", "Muse Spark Open", "reactive 117k 35 min 0.86; 16k 7.4/2.4 min 198k 22 min 0.90"),
]:
    rows = []
    for a, lab_ in (("reactive", "reactive"), ("proactive_1k", "1k"), ("proactive_4k", "4k"), ("proactive_16k", "16k")):
        if (mk, a) not in ALLS:
            continue
        S_ = ALLS[(mk, a)]
        w_ = [x[3] / 60 for r in S_ for x in r["waits"] if x[3] is not None]
        cmd = f" {np.mean(w_):.1f}/{np.median(w_):.1f} min" if a != "reactive" else ""
        s2, t = sh2.get((mk, a), (float("nan"), float("nan")))
        rows.append(f"{lab_}{cmd} {np.mean([sum(r['tok_min']) for r in S_]) / 1e3:.0f}k {t:.0f} min {s2 / 100:.2f}")
    eq(
        f"Tables onlinemodels / onlineci: {name}, command run mean/median, tokens per session, time to 50%, share at 2 h",
        "; ".join(rows),
        want,
    )

# --- Harvey LAB case study (Sec. 6, Fig. harveymain)
run("hv", [PY, "check/harvey/fig_data.py"])
hv = out["hv"][0]
E = lambda pat: (re.search(pat, hv, re.M) or [None, "?"])[1]
eq("Fig. harveymain left: no study E 0.319", E(r"^120 q: none E_log ([\d.]+)"), "0.319")
eq(
    "Fig. harveymain left: plain study, trace, E at P=16k/32k/64k/128k/256k",
    " ".join(
        E(rf"^plain study, trace in context +{k} .*E_log ([\d.]+)") for k in ("16k", "32k", "65k", "131k", "262k")
    ),
    "0.377 0.409 0.413 0.406 0.408",
)
eq(
    "Fig. harveymain left: wiki study, trace, E at P=16k/32k/64k/128k/256k",
    " ".join(
        E(rf"^wiki-instructed study, trace in context +{k} .*E_log ([\d.]+)")
        for k in ("16k", "32k", "65k", "131k", "262k")
    ),
    "0.452 0.466 0.474 0.478 0.483",
)
eq(
    "Fig. harveymain left / Sec. 6.2: parallel agents, notes, E at N=1/2/4/8 (0.585 at N=8)",
    " ".join(E(rf"^parallel studies, notes in context +{n} .*E_log ([\d.]+)") for n in (1, 2, 4, 8)),
    "0.499 0.511 0.561 0.585",
)
eq(
    "Fig. harveymain left / Sec. 6.2: serial rounds, notes, E at N=2/4/8 (0.547 at N=8)",
    " ".join(E(rf"^serial studies, notes in context +{n} .*E_log ([\d.]+)") for n in (2, 4, 8)),
    "0.492 0.512 0.547",
)
eq(
    "Fig. harveymain left / Sec. 6.2: RAG in context E 0.458, RLM E 0.515",
    f"{E(r'^  rag .*E_log ([\d.]+)')} {E(r'^  rlm  .*E_log ([\d.]+)')}",
    "0.458 0.515",
)
eq("Sec. 6.2: the hierarchical summary reaches E 0.589", E(r"^hierarchical summary .*E_log ([\d.]+)"), "0.589")
eq(
    "Fig. harveymain left: the two cheaper hierarchical-summary builds, E",
    f"{E(r'^  summary_l1 .*E_log ([\d.]+)')} {E(r'^  summary_l2 .*E_log ([\d.]+)')}",
    "0.499 0.553",
)
m = re.search(r"single_plain d131072 ([\d.]+),.*single_wiki d131072 ([\d.]+),", hv)
eq(
    "Sec. 6.1 / Fig. harveymain right: solver tool calls per task with the 128k study, wiki 11.5 against plain 17.8 (T=16k, seed 0)",
    f"{m[2]} {m[1]}" if m else "?",
    "11.5 17.8",
)
m = re.search(r"^  par N=1: read \[(\d+), (\d+), (\d+)\]", hv, re.M)
eq(
    "Fig. harveymain caption: a single wiki study of 128k tokens reads 69-211 documents",
    f"{min(map(int, m.groups()))}-{max(map(int, m.groups()))}" if m else "?",
    "69-211",
)
has(
    "Sec. 6.1: the wiki-style study is more efficient than the plain study at every budget P",
    "hv",
    "wiki > plain at every budget: True",
)
has(
    "Sec. 6.2: parallel studying matches or beats serial studying (checked at every N <= 8)",
    "hv",
    r"parallel >= serial at every N <= 8: True",
)
ktok = lambda v: f"{v / 1e6:.2f}M" if v >= 1e6 else (f"{v / 1e3:.0f}k" if v >= 1e3 else f"{v:.0f}")
for name, key, want in [
    ("RAG, in context (16k tokens)", "rag", "0.458 [0.413-0.505] $2.68, 0 study tokens, 17k to solver, 1 study"),
    ("RLM study (task-blind)", "rlm", "0.515 [0.467-0.562] $1.25, 1.45M study tokens, 339k to solver, 1 study"),
    ("Hierarchical summary L1", "summary_l1", "0.499 [0.450-0.547] $0.13, 124k study tokens, 127k to solver, 1 study"),
    ("Hierarchical summary L2", "summary_l2", "0.553 [0.504-0.604] $0.39, 297k study tokens, 301k to solver, 1 study"),
]:
    m = re.search(
        rf"^  {key} +E ([\d.]+) CI ([\d.]+)-([\d.]+) price ([\d.]+) study_tok (\d+) to_solver (\d+) studies (\d+)",
        hv,
        re.M,
    )
    # bootstrap CI endpoints depend on the resampling draw: match within 0.005, everything else exactly
    w = re.search(r"\[([\d.]+)-([\d.]+)\]", want)
    ci = (
        f"{w[1]}-{w[2]}"
        if m and abs(float(m[2]) - float(w[1])) <= 0.005 and abs(float(m[3]) - float(w[2])) <= 0.005
        else (f"{m[2]}-{m[3]}" if m else "?")
    )
    eq(
        f"Table harveyresults: {name}, E [95% CI, endpoints within 0.005], price, study tokens, to solver, studies",
        f"{m[1]} [{ci}] ${float(m[4]):.2f}, {ktok(int(m[5]))} study tokens, {ktok(int(m[6]))} to solver, {m[7]} study"
        if m
        else "?",
        want,
    )

# --- natural test-time compute (Sec. 7.1, Fig. tool_calls_at_test_time right)
run("nat", [PY, "check/natural_compute/natural_compute.py"])
nat = out["nat"][0]
m = re.search(
    r"^sweqa_pro  none .*calls=([\d.]+) .*\n(?:.*\n)*?^sweqa_pro  d16384 .*dacc=([-+][\d.]+) .*f=([\d.]+) \[.*calls=([\d.]+) ",
    nat,
    re.M,
)
eq(
    "Sec. 7.1 / Sec. 1: uncapped, a 16k study on SWE-QA-Pro cuts tool calls 46.9 -> 4.5 and thinking to 0.39x, accuracy within 0.01",
    f"calls {m[1]} -> {m[4]}, thinking {m[3]}x, |dacc| {abs(float(m[2])):.2f}" if m else "?",
    "calls 46.9 -> 4.5, thinking 0.39x, |dacc| 0.01",
)
m = re.search(r"^harvey +d65536 .*dacc=([-+][\d.]+) \[([-+][\d.]+),([-+][\d.]+)\] .*calls=[\d.]+ f=([\d.]+)", nat, re.M)
eq(
    "Sec. 7.1: Harvey LAB uncapped, a 64k study halves tool calls and lowers accuracy by 0.05 (95% CI excludes zero)",
    f"calls x{m[4]}, dacc {m[1]}, CI excludes 0: {float(m[3]) < 0}" if m else "?",
    "calls x0.51, dacc -0.05, CI excludes 0: True",
)

# --- compression (Sec. 7.2, Fig. summarize)
run("cmp", [PY, "check/compression/compression.py"])
cm = out["cmp"][0]
rt = lambda bed, M, kind: (
    re.search(rf"^{bed} M={M} summary .*?ret=([-\d.]+) \| native .*?ret=([-\d.]+)", cm, re.M) or [None, "?", "?"]
)[1 if kind == "summary" else 2]
eq(
    "Sec. 7.2: on AIME 2025 a 256-token summary keeps 0.97 of the gain, a native 16k study 0.83",
    f"{rt('aime25', 256, 'summary')} {rt('aime25', 16384, 'native')}",
    "0.97 0.83",
)
mx = lambda bed: max(float(x) for x in re.findall(rf"^{bed} M=\d+ summary \d+ tok ret=([-\d.]+)", cm, re.M))
eq(
    "Sec. 7.2: a summary keeps at most 0.95 of the gain on SWE-QA-Pro and 0.75 on StudyBench (GLM grades)",
    f"{mx('sweqa_pro'):.2f} {mx('studybench'):.2f}" if out["cmp"][1] == 0 else "?",
    "0.95 0.75",
)

# --- planted errors in the study (App. trust, Fig. corrupt): AIME 2024/2025/2026, P=16k study, DeepSeek-V4-Flash
run("pe", [PY, "check/planted_error/planted_error.py"])
pe = out["pe"][0]
g = lambda arm, T: re.search(
    rf"^{arm} +T= *{T} problems=(\d+) units=(\d+) acc ([\d.]+) \[([\d.]+),([\d.]+)\] copy ([\d.]+) \[([\d.]+),([\d.]+)\]",
    pe,
    re.M,
)
a, b = g("wrong_value", 64), g("wrong_value", 16384)
pc = lambda x: f"{float(x) * 100:.0f}"
eq(
    "App. trust: at T=64 the solver copies a planted wrong answer in 71% of cases (95% CI 61-81%, 56 problems whose study states the answer), at T=16k in 7% (2-12%)",
    f"{pc(a[6])}% ({pc(a[7])}-{pc(a[8])}%, {a[1]} problems), {pc(b[6])}% ({pc(b[7])}-{pc(b[8])}%)" if a and b else "?",
    "71% (61-81%, 56 problems), 7% (2-12%)",
)
units = {arm: g(arm, 64) for arm in ("no_study", "unchanged", "placebo", "wrong_value", "shift")}
eq(
    "Fig. corrupt caption: wrong value scored on 147 of 222 problem-seed studies; 74 AIME problems, 3 seeds (1 at T=64k); placebo run to T=32k only",
    f"{units['wrong_value'][2]} of {units['unchanged'][2]}; {units['unchanged'][1]} problems, seeds {int(units['unchanged'][2]) // int(units['unchanged'][1])} "
    f"(1 at 64k: {g('shift', 65536)[2] == g('shift', 65536)[1]}); placebo max T {max(int(t) for t in re.findall(r'^placebo +T= *(\d+)', pe, re.M))}"
    if all(units.values())
    else "?",
    "147 of 222; 74 problems, seeds 3 (1 at 64k: True); placebo max T 32768",
)
c = {arm: float(g(arm, 16384)[3]) for arm in ("no_study", "wrong_value", "shift")}
eq(
    "Fig. corrupt title: by T=16k a corrupted study is worth no study (wrong value and shift within 0.01 of no study)",
    f"{max(abs(c['wrong_value'] - c['no_study']), abs(c['shift'] - c['no_study'])) <= 0.01}",
    "True",
)

# --- amortisation (Sec. 4.4, Fig. amortize)
run("am", [PY, "check/amort/amort.py"])
be = {
    (n, int(p)): float(v)
    for n, p, v in re.findall(r"^(.+?)  P= *(\d+)k  break-even after n = ([\d.]+) ", out["am"][0], re.M)
}
rng_ = lambda p: (lambda v: f"{min(v):.0f}-{max(v):.0f}" if len(v) == 3 else f"missing ({v})")(
    [round(v) for (n, q), v in be.items() if q == p]
)
eq(
    "Sec. 4.4: studies break even after 9-11 tasks at 16k against 13-37 at 64k (targets 80/40/60%)",
    f"{rng_(16)} / {rng_(64)}",
    "9-11 / 13-37",
)

print(f"\n{npass} passed, {nfail} failed")
sys.exit(1 if nfail else 0)
