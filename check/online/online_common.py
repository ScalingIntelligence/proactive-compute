# Shared loader for the online checks. Reads the shipped, reduced session table
# results/online/sessions.jsonl (one JSON object per session, metadata only; the 8 tasks of Sec. 5,
# DeepSeek-V4-Flash with all four arms, Qwen3.8-27B and Muse Spark Open with the reactive and 16k arms; 32 seeds each).
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "results/online/sessions.jsonl")
TH = json.load(open(os.path.join(HERE, "thresholds.json")))  # MLE-bench median-human score per task
DT, NB = 0.1, 1200  # 6-second bins over the 2-hour session
TASKS = [
    "denoising-dirty-documents",
    "dogs-vs-cats-redux-kernels-edition",
    "leaf-classification",
    "tabular-playground-series-may-2022",
    "plant",
    "patent",
    "essay",
    "tweet",
]
DEEPSEEK = "deepseek-ai/DeepSeek-V4-Flash-0731"


def sessions():
    for l in open(SRC):
        yield json.loads(l)


def mask(runs):
    """Decode a run-length list [[i0, i1], ...] of 6-second bin indices into a boolean array of NB bins."""
    a = np.zeros(NB, bool)
    for i0, i1 in runs:
        a[i0:i1] = True
    return a


def paint(a, t0, t1):
    a[max(0, int(t0 / DT)) : min(NB, int(np.ceil(t1 / DT)))] = True
