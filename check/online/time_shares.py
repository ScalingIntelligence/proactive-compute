# Time shares for Sec. 5.2 and the caption of Fig. onlineutil: DeepSeek-V4-Flash-0731, 2-hour sessions, 8 tasks.
# Binned shares: 6-second bins, API-stall calls excluded from generation. Exact shares: union of all LLM-call intervals.
# Run: python3 time_shares.py   (reads results/online/sessions.jsonl)
import collections, numpy as np
from online_common import sessions, mask, paint, TASKS, DEEPSEEK, NB

ARMS = ["reactive", "proactive_1k", "proactive_4k", "proactive_16k"]


def shares(r):  # the paper's time-share definition: 6-second bins, API-stall calls excluded from generation
    gen, stall, wait = mask(r["gen_bins"]), mask(r["stall_bins"]), np.zeros(NB, bool)
    for w in r["waits"]:
        if w[3] is not None:
            paint(wait, w[0] - w[3] / 60, w[0])
    stall &= ~gen
    return np.array([(gen & ~wait).mean(), (gen & wait).mean(), stall.mean()])


S = collections.defaultdict(list)
for r in sessions():
    if r["model"] == DEEPSEEK:
        S[(r["task"], r["arm"])].append(r)
print("n", {a: sorted({len(S[(k, a)]) for k in TASKS}) for a in ARMS})
print("shares % [reactive gen, proactive gen, stall, idle]: per-task means, min-max over tasks; pooled mean")
for a in ARMS:
    T = np.array([np.mean([shares(r) for r in S[(k, a)]], 0) for k in TASKS])
    T = np.c_[T, 1 - T.sum(1)] * 100
    print(
        a,
        "min",
        T.min(0).round(1),
        "max",
        T.max(0).round(1),
        "mean",
        T.mean(0).round(1),
        "gen total",
        (T[:, 0] + T[:, 1]).min().round(1),
        (T[:, 0] + T[:, 1]).max().round(1),
    )
print(
    "for comparison, exact union of all LLM-call intervals (no bins, stalls included), % of 120 min, per-task means min/max/mean:"
)
for a in ARMS:
    u = np.array([np.mean([r["llm_union_min"] / 120 for r in S[(k, a)]]) for k in TASKS]) * 100
    print(f"  {a}: {u.min():.1f}-{u.max():.1f}, mean {u.mean():.1f}")
