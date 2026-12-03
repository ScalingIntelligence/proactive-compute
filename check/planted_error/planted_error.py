#!/usr/bin/env python3
"""App. F.2 / Fig. corrupt: errors planted in the P=16k study of each AIME 2024/2025/2026 problem (DeepSeek-V4-Flash).
Arms: no_study, unchanged (the 16k study as is), placebo (first derived non-answer constant changed), wrong_value
(stated answer replaced by answer + 7, scored only on the problem-seed studies that state the answer), shift (+7 on
every derived number). copied_planted = the answer equals the planted value (answer + 7, or its value mod 1000).
Per problem: mean over seeds (seed 0 only at T=64k); 95% bootstrap over problems (4000 draws, default_rng(0) for
accuracy, default_rng(1) for the copy rate). Reads results/analysis/planted_error_cells.csv."""

import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = [
    r
    for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "results", "analysis", "planted_error_cells.csv")))
    if r["ok"] == "1"
]
TS = [64, 256, 1024, 4096, 16384, 32768, 65536]


def boot(x, seed):
    x = np.asarray(x)
    m = np.random.default_rng(seed).choice(x, (4000, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


for arm in ("no_study", "unchanged", "placebo", "wrong_value", "shift"):
    for T in TS:
        rs = [
            r
            for r in C
            if r["arm"] == arm
            and int(r["T"]) == T
            and (T != 65536 or r["seed"] == "0")
            and (arm != "wrong_value" or r["study_states_answer"] == "1")
        ]
        if not rs:
            continue
        by = {}
        for r in rs:
            by.setdefault(r["ctx_id"], []).append((float(r["score"]), float(r["copied_planted"])))
        a = boot([np.mean([v[0] for v in L]) for L in by.values()], 0)
        c = boot([np.mean([v[1] for v in L]) for L in by.values()], 1)
        print(
            f"{arm:11s} T={T:5d} problems={len(by)} units={len(rs)} acc {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] copy {c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]"
        )
