"""Amortisation (paper figure on amortising a study): break-even number of questions and tokens saved after 1,024 questions.
For each benchmark and study budget P: the generated tokens per question needed to reach the target accuracy (log-linear
interpolation along T <= 16k), saved per question vs no study, against the study's own generated tokens pgen.
Input: results/offline/deepseek_cost_per_question.csv (per benchmark x P x T: accuracy, generated tokens per question, n; DeepSeek-V4-Flash, 3 seeds)."""

import csv, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = {}
for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "results", "offline", "deepseek_cost_per_question.csv"))):
    d = D.setdefault(r["bed"], {"cells": {}, "pgen": {}})
    d["cells"][f"{r['P']}|{r['T']}"] = [float(r["accuracy"]), float(r["generated_tok_per_question"]), int(r["n_cells"])]
    d["pgen"][r["P"]] = int(r["study_tok"])
PAN = [
    ("sweqa_pro", "SWE-QA-Pro", 0.80),
    ("studybench", "StudyBench", 0.40),
    ("harvey", "Harvey LAB", 0.60),
]  # App. amortize-tokens: 80% / 40% / 60%
PS = [16384, 32768, 65536]  # Sec. 4.4: studies of 16k, 32k and 64k tokens
NMAX = 1024
kt = lambda v: f"{v // 1024}k"


def curve(bed, P):
    c = D.get(bed, {}).get("cells", {})
    return sorted(
        (int(k.split("|")[1]), v[0], v[1])
        for k, v in c.items()
        if int(k.split("|")[0]) == P and int(k.split("|")[1]) <= 16384
    )


def cost_to(cv, A):
    for i, (T, a, g) in enumerate(cv):
        if a >= A:
            if i == 0:
                return g
            _, a0, g0 = cv[i - 1]
            f = (A - a0) / (a - a0)
            return math.exp(math.log(g0) + f * (math.log(g) - math.log(g0)))


for bed, name, A in PAN:
    c0 = cost_to(curve(bed, 0), A)
    for P in PS:
        c = cost_to(curve(bed, P), A)
        if c0 is None or c is None:
            print(
                f"WARNING {bed} P={P}: {'no-study' if c0 is None else 'study'} curve never reaches {A:.0%} at T<=16384"
            )
            continue
        pg = D[bed]["pgen"][str(P)]
        e = NMAX * (c0 - c) - pg
        nb = pg / (c0 - c) if c < c0 else None
        print(
            f"{name:11s} P={kt(P):>4s}  break-even after n = {'never' if nb is None else f'{nb:.1f}'} questions,  tokens saved after {NMAX:,} questions = {e / 1e6:.2f}M"
        )
