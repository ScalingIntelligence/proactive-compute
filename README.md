<div align="center">

<h1>Scaling Proactive Compute:<br>When Agents Anticipate the Task</h1>

**Shayan Talaei\*, Gino Chiaranaipanich\*, Amirreza Zeinali, Amir Youssefi, Azalia Mirhoseini†, Amin Saberi†**

Stanford University · Meta

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/abs/2612.00191)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://proactive-compute.stanford.edu)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

Agents often have their context, such as a code repository or a company's filesystem, before the task arrives, and
they sit idle while each tool call runs. **Proactive compute** is the work an agent does on its context in that time.
This repository contains the harness, configs and sample transcripts for the paper.

- **Before the task arrives (offline).** A 128k-token study lets the solver reach, at a test budget of 64 tokens,
  accuracy that otherwise takes a 15× larger test budget on SWE-QA-Pro and 7× on StudyBench.
- **After the task arrives (online).** On eight MLE-Bench tasks, agents that keep working while their commands run
  beat the median human score 1.6–2.0× sooner.
- **Beyond one context window.** On Harvey LAB's 112M-token legal filesystem, eight parallel agents and a
  hierarchical summary reach the highest test-time efficiency, the summary at under a quarter of the study cost.

<p align="center"><img src="assets/teaser.png" width="90%" alt="Studying before the task arrives shifts the accuracy curve to the left (left); agents that prepare while waiting for tools beat the median human score sooner (right)."></p>

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Reproducing the paper](#reproducing-the-paper)
  - [Offline studies (§4)](#offline-studies-4)
  - [Online agents (§5)](#online-agents-5)
  - [Harvey LAB (§6)](#harvey-lab-6)
  - [Inside the study (§7)](#inside-the-study-7)
- [Sample transcripts](#sample-transcripts)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

Python 3.12 or newer is required.

```bash
git clone https://github.com/ScalingIntelligence/proactive-compute.git
cd proactive-compute
pip install -e .                 # or: pip install -r requirements.txt
cp .env.example .env             # then fill in your keys and export them
```

Run every command from the repository root; config paths are relative to it.

Models are reached through three transports, set per config under `transport.kind`:

| Model | Transport | Needs |
|---|---|---|
| DeepSeek-V4-Flash, Qwen3.8-27B, Muse Spark Open | `vllm` | a vLLM server at `http://localhost:8000` |
| gpt-5.6-luna | `openai_responses` (via OpenRouter) | `OPENROUTER_API_KEY` |
| GLM-5.3-flash (judge) | `openrouter` | `OPENROUTER_API_KEY` |

## Quickstart

Plan a run and print its cost without calling any model. The estimate uses the `price` of the config (provider rates at the
time of the paper runs) and rough per-call token counts, so treat it as an order of magnitude; arms that put a large
document in the prompt (such as the Harvey summary) cost more than it shows.

```bash
python -m proactive.cli offline/configs/deepseek_aime25.json --dry-run
```

Then run it. The CLI writes one study per context and answers every task at every pair of study budget `P` and
test budget `T`. Output goes to `runs/<run_name>/`.

```bash
python -m proactive.cli offline/configs/deepseek_aime25.json
```

## Reproducing the paper

### Offline studies (§4)

One config per model and benchmark in `offline/configs/`, named `<model>_<benchmark>.json`
(`model` ∈ `deepseek`, `qwen`, `spark`, `luna`), with the full task sets and seeds 0–2 of the paper runs.
gpt-5.6-luna uses smaller sets (at most 30 contexts per benchmark, 5 SWE-QA-Pro repositories, no `studybench_openclaw`)
and a single `luna_harvey.json` (30 of the 50 tasks in `eval50.txt`) in place of the three group configs.

| Benchmark | Config | Notes |
|---|---|---|
| AIME 2024 / 2025 / 2026 | `*_aime24.json`, `*_aime25.json`, `*_aime26.json` | |
| HMMT | `*_hmmt.json` | |
| ARC-AGI-1 | `*_arc.json` | |
| MIR-Bench | `*_mir.json` | |
| StudyBench | `*_studybench_dspy.json`, `*_studybench_openclaw.json` | needs the repositories below |
| SWE-QA-Pro | `*_sweqa_pro.json` | needs the repositories below |
| Harvey LAB | `{deepseek,qwen,spark}_harvey_group{1,2,3}.json`, `luna_harvey.json` | 3 studies per seed, one per group of 40 tasks; reads the upstream store (no text mirror), as the paper's §4 runs; needs Harvey LAB, see [§6](#harvey-lab-6) |

SWE-QA-Pro, StudyBench and Harvey LAB are graded by GLM-5.3-flash. Harvey configs call it directly. For SWE-QA-Pro and
StudyBench, the `correct` field the CLI writes is a quick grade by the solver model itself (set `DEFER_JUDGE=1` to skip it);
the paper's numbers come from `offline/grade_glm.py`, which re-grades all three:

```bash
python offline/grade_glm.py 'runs/deepseek_sweqa_pro/cells/*.json' --out runs/deepseek_sweqa_pro/judge_glm.jsonl --hosted
```

StudyBench and SWE-QA-Pro read pinned copies of their repositories (several GB; the OpenClaw repository alone is about 20 GB):

```bash
while IFS=$'\t' read -r bench name url commit; do
  git clone -q "$url" "data/$bench/corpus/$name"
  git -C "data/$bench/corpus/$name" checkout -q "$commit"
done < proactive/benchmarks/corpora.tsv
```

### Online agents (§5)

The online agent runs MLE-Bench tasks in Docker. Install the host packages with `pip install -e ".[online]"`
(`mlebench` at `507f92e`, `py7zr`, `kaggle`), set up Kaggle credentials and accept each competition's rules on Kaggle. The sandbox has no network, so
pretrained weights come from a local cache that is mounted read-only at `/hf`; build it once with the image.

```bash
docker build -t mlebench-env-b200:v1 online/image
mkdir -p $HOME/hf_cache
docker run --rm --user $(id -u):$(id -g) -v $HOME/hf_cache:/out -v $PWD/online/image:/src mlebench-env-b200:v1 \
  python /src/build_cache.py /src/hf_cache_models.txt /out              # model-weight cache (AG_HF_CACHE)
export AG_DATA_ROOT=$PWD/online/mle/data
mlebench prepare -c denoising-dirty-documents --data-dir $AG_DATA_ROOT --keep-raw   # and the other seven tasks
python online/mle/prep_denoise_grouped.py                                   # grouped train/test split for Denoise

sudo systemctl start ag.slice
sudo systemctl set-property --runtime ag.slice CPUQuota=2300% MemoryMax=199G TasksMax=4096
AG_CGROUP_PARENT=ag.slice AG_RUNTIME=docker AG_IMAGE=mlebench-env-b200:v1 \
AG_WALL_S=7200 AG_CMD_TIMEOUT=1800 AG_THREADS=23 AG_MEM_GB=199 AG_GPU_ID=0 AG_GPU="B200 (192 GB)" \
AG_MODEL=deepseek-ai/DeepSeek-V4-Flash-0731 AG_BASE_URL=http://localhost:8000/v1 AG_KEY_ENV=AG_DUMMY_KEY AG_DUMMY_KEY=x \
AG_EXTRA_JSON='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' AG_REPLY_TOK=32768 \
AG_HF_CACHE=$HOME/hf_cache python online/agent.py denoising-dirty-documents proactive_4k 1
```

The positional arguments are the task, the agent and the seed. Agents: `reactive`, `proactive_uncapped`, and
`proactive_1k`, `proactive_4k`, `proactive_16k` (proactive with 1k, 4k or 16k tokens per wait).
`online/mle/data_manifest.md5` holds the checksums of the prepared data. `AG_GPU_ID=""` runs without a GPU for testing;
the system prompt still describes the GPU set in `AG_GPU`.

### Harvey LAB (§6)

Harvey LAB's sandbox calls `podman`; with Docker, the shim below maps it.

```bash
UP=proactive/benchmarks/harveybench/upstream
git clone https://github.com/harveyai/harvey-labs $UP
git -C $UP checkout $(cat proactive/benchmarks/harveybench/patches/harvey-labs-commit.txt)
git -C $UP apply ../patches/harvey-labs-patches.diff
mkdir -p $UP/.shim && printf '#!/bin/sh\nexec docker "$@"\n' > $UP/.shim/podman && chmod +x $UP/.shim/podman

FK=$UP/tasks/firm-knowledge
mkdir -p data/harvey/dms && cp -r $FK/dms/matters data/harvey/dms/matters && ln -s $PWD/$FK/tasks data/harvey/tasks
python harvey/extract_txt.py $FK/dms data/harvey/dms               # plain-text mirror

python -m proactive.cli harvey/configs/single_wiki.json            # single-agent wiki study (§6.1); also single_plain
B=harvey/build_notes.py                                            # multi-agent studies (§6.2), 128k tokens per agent
python $B partitions 2 4 8
for N in 2 4 8; do for i in $(seq 0 $((N-1))); do
  python $B cfg parallel $N $i && python -m proactive.cli runs/harvey/configs/parallel${N}_p$(printf %02d $i).json; done; done
python $B round1                                                   # serial round 1 = the single wiki study
for k in 2 3 4 5 6 7 8; do python $B cfg serial $k && python -m proactive.cli runs/harvey/configs/serial_round$(printf %02d $k).json && python $B extract $k; done
for N in 1 2 4 8; do python $B compose parallel $N; done
for N in 2 4 8;   do python $B compose serial $N; done
python -m proactive.cli harvey/configs/multi_agent.json            # solver with the notes, graded by GLM-5.3-flash
```

The single-agent and multi-agent configs run 30 of the 120 tasks; the `_q90` variants (`single_plain_q90`, `single_wiki_q90`,
`multi_agent_q90`) run the other 90, and the paper reports all 120.

The hierarchical summary (§6.3) is one reasoning-free call per matter, $0.41 in the paper. `harvey/notes/summary_l3/index.md` is the
index the paper's solver read; `python harvey/build_summary.py build` then `compose` rebuilds it, and
`python -m proactive.cli harvey/configs/hierarchical_summary.json` runs the solver on all 120 tasks.

### Inside the study (§7)

| Experiment | Command |
|---|---|
| Compress the 128k studies to `M` tokens (§7.2) | `python analysis/compress_forced.py aime25 runs/deepseek_aime25/chains` |
| Solver reads an `M`-token summary (§7.2) | `python -m proactive.cli analysis/configs/compress_M256_aime25.json` |
| Uncapped test-time compute (§7.1) | `python -m proactive.cli analysis/configs/uncapped_sweqa_pro.json` |
| Planted errors in the study (App. F.2) | `python -m proactive.cli analysis/configs/planted_error_wrong_value_aime25.json` |

These runs reuse the studies of the DeepSeek offline run: link them first, for example
`mkdir -p runs/compress_M256_aime25 && ln -s $PWD/runs/deepseek_aime25/chains runs/compress_M256_aime25/chains`.
The configs set `require_chains`, so a run with a missing study stops with an error instead of running a new 128k study.

## Sample transcripts

Each section folder has a `rollouts/` directory with full transcripts in plain JSON.

- `study_P<P>` is a study trace of `P` generated tokens.
- `test_P<P>_T<T>` is a test-time trace with a test budget of `T` tokens. The solver gets the `P`-token study as a
  memory block in its first user turn (`P0` means no study). On the OpenAI Responses API it also receives the
  study's encrypted reasoning.
- Online files are whole sessions, named by agent and budget per wait.

## Repository layout

```
proactive/          the harness
  cli.py            entry point: python -m proactive.cli <config.json>
  core/             study and solve loops, budget forcing, model transports
  beds/             one test bed per benchmark (tools, grading)
  benchmarks/       frozen task sets and pinned corpora (corpora.tsv)
  methods/          parsing of study arms (budgets, static artifacts)
  data/             checksums for the frozen task sets
  prompts.py        study and solver prompts
offline/            configs and sample transcripts for §4
online/             MLE-Bench agent (agent.py), Docker image, data preparation, samples for §5
harvey/             Harvey LAB studies, note builder, configs, samples for §6
analysis/           compression, uncapped and planted-error experiments for §7
results/            seed means and per-cell tables behind the paper (numbers only)
check/              python check/run.py recomputes the paper's numbers from results/
assets/             figures used in this README
```

## Citation

```bibtex
@misc{talaei2026proactive,
  title  = {Scaling Proactive Compute: When Agents Anticipate the Task},
  author = {Talaei, Shayan and Chiaranaipanich, Gino and Zeinali, Amirreza and
            Youssefi, Amir and Mirhoseini, Azalia and Saberi, Amin},
  year   = {2026},
  url    = {https://arxiv.org/abs/2612.00191}
}
```

## License

The code is released under the [MIT License](LICENSE). The benchmark data in
`proactive/benchmarks/` and the excerpts of it in the rollouts keep their own
licenses; see [DATA_LICENSES.md](DATA_LICENSES.md). HMMT and AIME 2026 are
CC-BY-NC-SA-4.0 (non-commercial).
