# Share of seeds whose best score so far beats the MLE-bench median human (Fig. 1 right, Fig. onlinemain, and the
# "half of the sessions beat the median human" minutes). A seed without a graded submission does not beat it.
# Equal-weight mean over the 8 tasks.
# DeepSeek-V4-Flash-0731 (all arms); Qwen3.8-27B and Muse Spark Open (reactive and 16k). Run: python3 share_median_human.py
import collections, numpy as np
from online_common import sessions, TH, TASKS

ARMS = ["reactive", "proactive_1k", "proactive_4k", "proactive_16k"]
Gt = np.arange(0, 121, 1.0)
S = collections.defaultdict(list)
for r in sessions():
    mn = TH[r["task"]]["minimize"]
    b = np.full(len(Gt), np.nan)
    best = None
    for t, s, st in sorted(r["snaps"], key=lambda x: x[0]):
        if st == "ok" and s is not None:
            best = s if best is None else (min(best, s) if mn else max(best, s))
            b[Gt >= t] = best
    S[(r["model"].split("/")[1], r["task"], r["arm"])].append(b)
for m in sorted({k[0] for k in S}):
    for a in ARMS:
        if (m, TASKS[0], a) not in S:
            continue
        pt = []
        for k in TASKS:
            X = np.array(S[(m, k, a)])
            med, mn = TH[k]["median"], TH[k]["minimize"]
            beat = np.where(np.isnan(X), 0, (X <= med) if mn else (X >= med)).astype(float)
            pt.append(beat.mean(0))
        R = 100 * np.mean(pt, 0)
        print(
            m,
            a,
            "n/task",
            sorted({len(S[(m, k, a)]) for k in TASKS}),
            "30min %.1f 60 %.1f 120min %.1f" % (R[30], R[60], R[120]),
            "50% at",
            next((float(t) for t, v in zip(Gt, R) if v >= 50), None),
        )
