#!/usr/bin/env python3
"""Sec. 7.1 / Fig. tool_calls_at_test_time (right): natural (self-chosen) test-time compute, from the shipped per-cell table.
Per bed x arm: MEAN thinking tokens and MEAN tool calls per question, as a FRACTION of the no-study mean (ratio of question
means, paired on questions present in both arms; seeds averaged within a question), 95% question bootstrap (2,000).
Accuracy per arm (score = GLM-5.3-Flash grade; the self-judge grade for the one Harvey cell without one) + paired Δacc CI.
Reads results/analysis/uncapped_test_cells.csv."""

import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(HERE, "..", "..", "results", "analysis", "uncapped_test_cells.csv")
ARMS = ["none", "d64", "d256", "d1024", "d4096", "d16384", "d32768", "d65536"]
BEDS = ["sweqa_pro", "studybench", "harvey"]
ROWS = list(csv.DictReader(open(CELLS)))


def load(bed):
    """per (arm, question): mean over seeds of (score, thinking tokens, tool calls)."""
    out = {}
    for c in ROWS:
        if c["bed"] != bed:
            continue
        out.setdefault((c["arm"], c["q_id"]), []).append((float(c["score"]), int(c["think_tok"]), int(c["tool_calls"])))
    return {k: np.mean(v, axis=0) for k, v in out.items()}, {k: len(v) for k, v in out.items()}


def ratio_ci(a, b, rng, B=2000):
    """ratio of means a/b over paired questions, question bootstrap."""
    m = a.mean() / b.mean()
    ix = rng.integers(0, len(a), (B, len(a)))
    r = a[ix].mean(1) / np.maximum(b[ix].mean(1), 1e-9)
    return [float(m), *map(float, np.percentile(r, [2.5, 97.5]))]


def diff_ci(a, b, rng, B=2000):
    d = a - b
    ix = rng.integers(0, len(d), (B, len(d)))
    return [float(d.mean()), *map(float, np.percentile(d[ix].mean(1), [2.5, 97.5]))]


for bed in BEDS:
    Q, N = load(bed)
    rng = np.random.default_rng(0)
    for a in ARMS:
        qs = sorted(q for (aa, q) in Q if aa == a and ("none", q) in Q)
        A = np.array([Q[(a, q)] for q in qs])
        Z = np.array([Q[("none", q)] for q in qs])
        acc, think, calls = A.mean(0)
        ft, fc, da = ratio_ci(A[:, 1], Z[:, 1], rng), ratio_ci(A[:, 2], Z[:, 2], rng), diff_ci(A[:, 0], Z[:, 0], rng)
        print(
            f"{bed:10s} {a:7s} nq={len(qs):3d} cells={sum(N[(a, q)] for q in qs):3d} acc={acc:.3f} dacc={da[0]:+.2f} [{da[1]:+.2f},{da[2]:+.2f}] "
            f"think={think:.0f} (med {np.median(A[:, 1]):.0f}) f={ft[0]:.2f} [{ft[1]:.2f},{ft[2]:.2f}] "
            f"calls={calls:.1f} f={fc[0]:.2f} [{fc[1]:.2f},{fc[2]:.2f}]"
        )
