#!/usr/bin/env python3
"""Harvey LAB case study (Sec. 6, Fig. harveymain): recompute the plotted test-time efficiencies and the quoted counts
from the shipped per-cell tables. Usage: python3 check/harvey/fig_data.py [results/harvey]
Inputs: study_and_notes_cells.csv (no study, single studies, N-agent notes, hierarchical summary), rag_rlm_cells.csv (RAG, RLM,
the two cheaper hierarchical-summary builds; with the answer-call input tokens), baseline_builds.csv (their build ledgers),
documents_read.csv (documents read by the N-agent studies).
E (test-time efficiency, T <= 16k) per question = (s64/2 + s256 + s1024 + s4096 + s16384/2) / 4, where s_T is the
GLM-5.3-Flash score at test budget T averaged over seeds; then the mean over questions; 95% bootstrap CI over questions
(2000 resamples, numpy default_rng(0), drawn in the same order as the paper's analysis, so the CIs match it)."""

import csv, collections, os, sys, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "results", "harvey")
Ts = [64, 256, 1024, 4096, 16384]
rng = np.random.default_rng(0)
rd = lambda f: list(csv.DictReader(open(os.path.join(D, f))))
cells = rd("study_and_notes_cells.csv")
Q120 = sorted({r["q_id"] for r in cells})
FAM = {"single_plain": "plain", "single_wiki": "wiki", "multi_agent": "notes"}
C = collections.defaultdict(lambda: collections.defaultdict(list))
for r in cells:
    if r["glm_score"] != "":
        C[("none" if r["arm"] == "none" else FAM[r["run"]], r["arm"], int(r["T"]))][r["q_id"]].append(
            float(r["glm_score"])
        )
elog = lambda s: (s[0] / 2 + s[1] + s[2] + s[3] + s[4] / 2) / 4


def stat(fam, arm, qs):
    qs = sorted(q for q in qs if all(q in C[(fam, arm, T)] for T in Ts))
    if not qs:
        return 0, float("nan"), float("nan"), float("nan")
    per = np.array([elog([np.mean(C[(fam, arm, T)][q]) for T in Ts]) for q in qs])
    bs = [per[i].mean() for i in (rng.integers(0, len(qs), len(qs)) for _ in range(2000))]
    return len(qs), per.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---- left panel: E of each study (120 questions)
n0, e0, lo0, hi0 = stat("none", "none", Q120)
print(f"120 q: none E_log {e0:.3f} [{lo0:.3f},{hi0:.3f}] n={n0}")
pts = {}
for fam in ("plain", "wiki"):
    pts[fam] = [(f"{Rk // 1000}k", *stat(fam, f"d{Rk}", Q120)[1:]) for Rk in (16384, 32768, 65536, 131072, 262144)]
pts["par"] = [(str(N), *stat("notes", f"parallel{N}", Q120)[1:]) for N in (1, 2, 4, 8)]
pts["ser"] = [
    (str(N), *stat("notes", "parallel1" if N == 1 else f"serial{N}", Q120)[1:]) for N in (1, 2, 4, 8)
]  # N=1: the same single agent
NAME = {
    "plain": "plain study, trace in context",
    "wiki": "wiki-instructed study, trace in context",
    "par": "parallel studies, notes in context",
    "ser": "serial studies, notes in context",
}
for fam, L in pts.items():
    for name, e, lo, hi in L:
        print(f"{NAME[fam]:42s} {name:6s} E_log {e:.3f} [{lo:.3f},{hi:.3f}]  dE {e - e0:+.3f}")
n3, e3, lo3, hi3 = stat("notes", "summary_l3", Q120)
print(f"hierarchical summary (index lines + pages) E_log {e3:.3f} [{lo3:.3f},{hi3:.3f}] n={n3}")
# ---- reference points and the two cheaper hierarchical-summary builds (one seed)
by = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rd("rag_rlm_cells.csv"):
    if r["glm_score"] != "":
        by[r["method"]][r["q_id"]][int(r["T"])] = float(r["glm_score"])
print("\nbaselines (120 q)")
for m in sorted(by):
    per = [elog([v[T] for T in Ts]) for q, v in by[m].items() if len(v) == 5]
    print(f"  {m:20s} n={len(per):3d}  E_log {np.mean(per):.3f}")
# ---- Table harveyresults rows of RAG, RLM and the L1/L2 summaries: 95% CI (a fresh default_rng(0), in the paper's method order),
# list price of the build (StreamLake DeepSeek-V4-Flash-0731 list prices of App. amortize-cost; RAG: its embedding tokens at the
# text-embedding-3-small list price of $0.02 per 1M), study (build output) tokens, and the extra prompt the solver reads
# (mean answer-call input tokens at T=64 minus the 10.1k of a run without a study, Table harveyresults caption).
print("\nmethod table (CI, price, study tokens, to solver)")
rng_b = np.random.default_rng(0)
BU = {r["method"]: r for r in rd("baseline_builds.csv")}
ain, seeds = collections.defaultdict(list), collections.defaultdict(set)
for r in rd("rag_rlm_cells.csv"):
    seeds[r["method"]].add(r["seed"])
    if r["T"] == "64":
        ain[r["method"]].append(int(r["answer_in_tok"]))
for m in ("rag", "rlm", "summary_l1", "summary_l2"):
    per = np.array([elog([v[T] for T in Ts]) for q, v in by[m].items() if q in Q120 and len(v) == 5])
    bs = per[rng_b.integers(0, len(per), (2000, len(per)))].mean(1)
    b = {k: int(v) for k, v in BU[m].items() if k != "method"}
    price = (
        b["build_in_tok"] * 0.02e-6
        if m == "rag"
        else (
            (b["build_in_tok"] - b["build_cached_tok"]) * 0.132
            + b["build_cached_tok"] * 0.0042
            + b["build_out_tok"] * 0.396
        )
        * 1e-6
    )
    print(
        f"  {m:11s} E {per.mean():.3f} CI {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f} price {price:.3f} "
        f"study_tok {b['build_out_tok']} to_solver {np.mean(ain[m]) - 10100:.0f} studies {len(seeds[m])}"
    )
# ---- right panel: solver tool calls per task, T=16k, study seed 0
tc = collections.defaultdict(list)
for r in cells:
    if r["T"] == "16384" and r["seed"] == "0":
        tc[(r["run"], r["arm"])].append(int(r["tool_calls"]))
print(
    "\ntool calls per task at T=16k, seed 0:",
    ", ".join(f"{a} {b} {np.mean(v):.1f}" for (a, b), v in sorted(tc.items())),
)
# ---- middle panel: documents read in full (seed 0 / 1 / 2) vs study output tokens
print("\nbreadth: docs read in full (seed 0 / 1 / 2, mean) vs study output tokens")
BR = {(r["kind"], int(r["N"]), int(r["seed"])): r for r in rd("documents_read.csv")}
for kind in ("par", "ser"):
    for N in (1, 2, 4, 8):
        rs = [r for r in (BR.get(("par" if N == 1 else kind, N, s)) for s in range(3)) if r]
        print(
            f"  {kind} N={N}: read {[int(r['docs_read']) for r in rs]} mean {np.mean([int(r['docs_read']) for r in rs]):.0f}  tok {np.mean([int(r['study_out_tok']) for r in rs]):,.0f}"
        )
# ---- checks of the paper's claims
P, W = [p[1] for p in pts["plain"]], [p[1] for p in pts["wiki"]]
par8 = {p[0]: p[1] for p in pts["par"]}
ser8 = {p[0]: p[1] for p in pts["ser"]}
print("\nchecks")
print(f"  wiki > plain at every budget: {all(w > p for w, p in zip(W, P))}")
print(
    f"  parallel >= serial at every N <= 8: {all(par8[k] >= ser8[k] - 1e-9 for k in par8)} {[(k, round(float(par8[k]), 3), round(float(ser8[k]), 3)) for k in par8]}"
)
