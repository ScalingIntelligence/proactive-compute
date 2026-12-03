# Data licenses

The code in this repository is under the [MIT License](LICENSE). The benchmark
data in `proactive/benchmarks/` is not ours. Each benchmark keeps the license of
its source, listed below. Each benchmark folder also has a short `LICENSE` file.

Common changes we made to every benchmark in `proactive/benchmarks/<name>/v1/`:
we froze a fixed set of items, split each item into a context (shown at study
time) and a question (shown at test time), and stored them as `contexts.jsonl`
and `questions.jsonl` with a `MANIFEST.json` (source, counts, sha256, leakage
audit). The `subsets/` files only list item ids.

## Summary

| folder | source | license |
|---|---|---|
| `aime24` | [letta-ai/stateful-aime-2024](https://huggingface.co/datasets/letta-ai/stateful-aime-2024) | no license stated (see below) |
| `aime25` | [letta-ai/stateful-aime-2025](https://huggingface.co/datasets/letta-ai/stateful-aime-2025) | no license stated (see below) |
| `aime26` | [MathArena/aime_2026](https://huggingface.co/datasets/MathArena/aime_2026) | CC-BY-NC-SA-4.0 |
| `hmmt` | [MathArena/hmmt_feb_2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026), [hmmt_nov_2025](https://huggingface.co/datasets/MathArena/hmmt_nov_2025), [hmmt_feb_2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025) | CC-BY-NC-SA-4.0 |
| `arc` | ARC-AGI-1 evaluation set, [fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI), loaded from the mirror [dataartist/arc-agi](https://huggingface.co/datasets/dataartist/arc-agi) | Apache-2.0 |
| `mir` | [kaiyan289/MIR-Bench](https://huggingface.co/datasets/kaiyan289/MIR-Bench) | Apache-2.0 |
| `studybench` | [jacobli/studybench](https://huggingface.co/datasets/jacobli/studybench) | CC-BY-4.0 (code excerpts: MIT) |
| `sweqa_pro` | [TIGER-Lab/SWE-QA-Pro-Bench](https://huggingface.co/datasets/TIGER-Lab/SWE-QA-Pro-Bench) | MIT |
| `harveybench` | [harveyai/harvey-labs](https://github.com/harveyai/harvey-labs) | MIT |

## AIME 2024 and AIME 2025 (`aime24`, `aime25`)

- Source: the stateful AIME splits from Letta, which divide each AIME problem
  into a context and a question.
- License: the Hugging Face dataset cards state no license. The accompanying
  code repository, [letta-ai/sleep-time-compute](https://github.com/letta-ai/sleep-time-compute),
  is MIT, but that license covers the code, not clearly the data. The problems
  are from the AIME competitions of the Mathematical Association of America
  (MAA). We did not find an explicit license for these problem texts. We
  redistribute them for non-commercial research and evaluation only, with
  credit to the MAA and to Letta.
- Changes: we kept the upstream Letta context/question split. We removed 4 items
  per year (empty fields, or a failed leakage audit; listed in `MANIFEST.json`)
  and gave ids a year prefix. 26 items per year.
- Citation:

```bibtex
@article{lin2025sleeptime,
  title   = {Sleep-time Compute: Beyond Inference Scaling at Test-time},
  author  = {Lin, Kevin and Snell, Charlie and Wang, Yu and Packer, Charles and
             Wooders, Sarah and Stoica, Ion and Gonzalez, Joseph E.},
  journal = {arXiv preprint arXiv:2504.13171},
  year    = {2025}
}
```

## AIME 2026 and HMMT (`aime26`, `hmmt`)

- Source: MathArena datasets `MathArena/aime_2026`, `MathArena/hmmt_feb_2026`,
  `MathArena/hmmt_nov_2025`, `MathArena/hmmt_feb_2025`. The original problems are
  from the AIME 2026 and HMMT competitions.
- License: CC-BY-NC-SA-4.0 (stated on each dataset card). Our derived splits are
  shared under the same license: non-commercial use, attribution, share-alike.
- Changes: we made our own context/question split with a mechanical
  last-statement rule plus a few manual fixes (the method of Lin et al. 2025,
  Appendix J). We excluded problems with figures and problems with a single
  statement. Gold answers are verbatim. 22 AIME 2026 items; 75 HMMT items.
- Citation:

```bibtex
@article{dekoninck2026matharena,
  title         = {Beyond Benchmarks: MathArena as an Evaluation Platform for Mathematics with LLMs},
  author        = {Dekoninck, Jasper and Jovanovi{\'c}, Nikola and Gehrunger, Tim and
                   R{\"o}gnvaldsson, K{\'a}ri and Petrov, Ivo and Sun, Chenhao and Vechev, Martin},
  year          = {2026},
  eprint        = {2605.00674},
  archivePrefix = {arXiv}
}
```

## ARC (`arc`)

- Source: the 400-task evaluation set of ARC-AGI-1 by François Chollet,
  [github.com/fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI). We loaded
  it from the Hugging Face mirror `dataartist/arc-agi`, which states no license
  of its own.
- License: Apache-2.0 (license of the upstream ARC-AGI repository).
- Changes: context = the demonstration pairs of a task; question = one held-out
  test input. All test inputs are kept (419 questions over 400 tasks).
- Citation:

```bibtex
@article{chollet2019measure,
  title   = {On the Measure of Intelligence},
  author  = {Chollet, Fran{\c{c}}ois},
  journal = {arXiv preprint arXiv:1911.01547},
  year    = {2019}
}
```

## MIR-Bench (`mir`)

- Source: `MIR-Core.parquet` from `kaiyan289/MIR-Bench`.
- License: Apache-2.0 (dataset card).
- Changes: we kept the 512-shot rows (150 functions x 10 targets). Context =
  the shot block; question = the target input. We dropped the prompt header.
- Citation:

```bibtex
@article{yan2025mirbench,
  title   = {MIR-Bench: Can Your LLM Recognize Complicated Patterns via Many-Shot In-Context Reasoning?},
  author  = {Yan, Kai and Ling, Zhan and Liu, Kang and Yang, Yifan and Fan, Ting-Han and
             Shen, Lingfeng and Du, Zhengyin and Chen, Jiecao},
  journal = {arXiv preprint arXiv:2502.09933},
  year    = {2025}
}
```

## StudyBench (`studybench`)

- Source: `jacobli/studybench` (50 questions on two repositories, DSPy and
  OpenClaw, at pinned commits).
- License: CC-BY-4.0 for the questions, gold answers and rubrics. Embedded code
  excerpts come from DSPy and OpenClaw and stay under their MIT licenses
  (dataset card).
- Changes: context = the pinned repository; question = the expert question. We
  froze the evidence spans in the item metadata for the judge.
- Citation: Hugging Face dataset `jacobli/studybench`,
  https://huggingface.co/datasets/jacobli/studybench (the card gives no BibTeX).

## SWE-QA-Pro (`sweqa_pro`)

- Source: `TIGER-Lab/SWE-QA-Pro-Bench`.
- License: MIT (dataset card). Copyright and credit stay with the authors.
- Changes: we kept the 14 repositories we could clone at the pinned commit
  (140 questions); the 12 others are listed in `MANIFEST.json`. Context = the
  repository; question = the expert question.
- Citation:

```bibtex
@article{cai2026sweqapro,
  title   = {SWE-QA-Pro: A Representative Benchmark and Scalable Training Recipe for Repository-Level Code Understanding},
  author  = {Cai, Songcheng and Lyu, Zhiheng and Ni, Yuansheng and Chen, Xiangchao and
             Zhou, Baichuan and Zhu, Shenzhe and Lu, Yi and Wang, Haozhe and Ruan, Chi and
             Schneider, Benjamin and Zhang, Weixu and Li, Xiang and Zheng, Andy and
             Zhang, Yuyu and Nie, Ping and Chen, Wenhu},
  journal = {arXiv preprint arXiv:2603.16124},
  year    = {2026}
}
```

## Harvey LAB (`harveybench`)

- Source: [harveyai/harvey-labs](https://github.com/harveyai/harvey-labs) at
  the commit in `patches/harvey-labs-commit.txt`.
- License: MIT (repository license). Copyright and credit stay with Harvey AI.
- Changes: we ship only task-id lists (`tasks*.txt`, `eval50.txt`) and a patch
  to the Harvey LAB harness (`patches/harvey-labs-patches.diff`). The task
  documents and rubrics are not copied here; clone the upstream repository.
- Citation:

```bibtex
@misc{harveylab2026,
  title  = {{Harvey LAB}: The Legal Agent Benchmark},
  author = {{Harvey AI}},
  year   = {2026},
  url    = {https://github.com/harveyai/harvey-labs}
}
```

## Repository corpora (`corpora.tsv`)

`corpora.tsv` lists the Git repositories (URL and commit) that the SWE-QA-Pro
and StudyBench contexts use. We do not ship these repositories. The code clones
them, and each keeps its own license.

## Rollouts

The sample rollouts in `offline/rollouts/`, `harvey/rollouts/`,
`analysis/rollouts/` and `online/rollouts/` contain excerpts of the benchmark
data above (problems, contexts, documents, code). Those excerpts stay under the
license of their benchmark.

## MLE-bench / Kaggle (online experiments)

The online experiments use tasks from [MLE-bench](https://github.com/openai/mle-bench)
(MIT, OpenAI), which are built on Kaggle competitions. We do not ship any
MLE-bench or Kaggle competition data. The rollouts in `online/rollouts/` contain
only agent command output; Kaggle data stays under the Kaggle competition rules.

```bibtex
@article{chan2024mlebench,
  title   = {MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering},
  author  = {Chan, Jun Shern and Chowdhury, Neil and Jaffe, Oliver and Aung, James and
             Sherburn, Dane and Mays, Evan and Starace, Giulio and Liu, Kevin and Maksin, Leon and
             Patwardhan, Tejal and Weng, Lilian and M{\k{a}}dry, Aleksander},
  journal = {arXiv preprint arXiv:2410.07095},
  year    = {2024}
}
```
