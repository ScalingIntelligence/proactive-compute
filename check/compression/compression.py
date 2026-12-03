#!/usr/bin/env python3
"""Sec. 7.2 / Fig. summarize: compressing the P=131072 study to a summary of about M tokens.
Per benchmark and M it compares the summary (runs compress_M<M>_<bed>: arm d131072 reading the summary), the native study
stopped at M (arm d<M> of the reference run deepseek_<bed>), the full 128k study (arm d131072) and no study (arm none).
E = weighted mean accuracy over T <= 16k (weights 0.1, 0.2, 0.2, 0.2, 0.15 for T = 64 .. 16384, renormalised to sum 1).
retention = (E_x - E_none) / (E_full - E_none), on the (ctx, q, seed) items present at every T in all three arms.
x position in the figure = delivered size, the median artifact_tok of the arm's own cells (on the repository benchmarks a
native study delivers its tool observations too, so far more than M tokens).
Reads results/analysis/compression_cells.csv (score = GLM-5.3-Flash grade on sweqa_pro/studybench, exact match on aime25/hmmt).
Prints one line per benchmark x M."""

import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = {}
for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "results", "analysis", "compression_cells.csv"))):
    ROWS.setdefault(r["run"], []).append(r)
MS = [256, 1024, 4096, 16384, 32768, 65536]
W_RAW = {64: 0.1, 256: 0.2, 1024: 0.2, 4096: 0.2, 16384: 0.15}
W = {t: w / sum(W_RAW.values()) for t, w in W_RAW.items()}


def acc(run, arm):
    return {
        (r["ctx_id"], r["q_id"], r["seed"], int(r["T"])): float(r["score"])
        for r in ROWS.get(run, [])
        if r["arm"] == arm
    }


def tok(run, arm):
    v = [float(r["artifact_tok"]) for r in ROWS.get(run, []) if r["arm"] == arm and r["artifact_tok"] != ""]
    return float(np.median(v)) if v else None


def ret(x, none, full):
    items = set.intersection(*({k[:3] for k in d if k[3] == t} for d in (x, none, full) for t in W))
    if len(items) < 5:
        return None
    E = lambda d: sum(w * np.mean([d[i + (t,)] for i in items]) for t, w in W.items())
    return (E(x) - E(none)) / (E(full) - E(none))


for bed in ("aime25", "hmmt", "sweqa_pro", "studybench"):
    gen = f"deepseek_{bed}"
    none, full = acc(gen, "none"), acc(gen, "d131072")
    for M in MS:
        f, n = ret(acc(f"compress_M{M}_{bed}", "d131072"), none, full), ret(acc(gen, f"d{M}"), none, full)
        ft, nt = tok(f"compress_M{M}_{bed}", "d131072"), tok(gen, f"d{M}")
        print(
            f"{bed} M={M} summary "
            + (f"{ft:.0f} tok ret={f:.2f}" if f is not None else "n/a")
            + " | native "
            + (f"{nt:.0f} tok ret={n:.2f}" if n is not None else "n/a")
        )
