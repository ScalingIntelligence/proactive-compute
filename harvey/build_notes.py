"""Multi-agent Harvey LAB studies (paper section "Multi-agent studying scales beyond the context window").
Run from the repository root. Env SET = "" (seed 0, the paper's eval set), "b" or "c" (replicate study sets, seed 1 / 2,
random partitions; used for the documents-read panel). Outputs: runs/harvey/ (study configs, partitions, chains, notes per
round) and harvey/notes/<arm>/index.md (what harvey/configs/multi_agent*.json read).

  partitions [N ...]        split data/harvey/dms by matter into N partitions (default N = 2 4 8; SET b/c: 8)
  cfg parallel N i          study config of agent i of N parallel agents  -> runs/harvey/configs/parallel<N>_p<ii>.json
  cfg serial K              study config of serial round K (K >= 2)        -> runs/harvey/configs/serial_round<KK>.json
  round1                    notes of serial round 1 = write-up of the single_wiki seed-SEED chain at P=131,072
  extract K                 notes of serial round K from its chain
  compose parallel|serial N harvey/notes/<parallel|serial><N>/index.md (parallel1 = the round-1 notes)

The paper's parallel partitions held only matters/ (no _txt text mirror); PARTITION_TXT=1 also links _txt/<matter>."""

import os, sys, json, shutil, random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = "runs/harvey"
DATA = "data/harvey"
SRC = f"{DATA}/dms"
X = os.environ.get("SET", "")
SEED = {"": 0, "b": 1, "c": 2}[X]
ROUND1 = f"runs/single_wiki/chains/dms__s{SEED}.json"
P = 131072
JUDGE = {
    "judge_mode": "single",
    "judge": {"kind": "openrouter", "model": "z-ai/glm-5.3-flash", "provider": "Z.AI", "effort": "medium"},
}
HEAD_CTX = "# Firm study notes (written before any question was asked)\n\n{what} The raw documents stay under /workspace/documents/matters/<matter-id>/; confirm and quote from them.\n\n"


def cfg(name, outdir, bed_cfg, notes):
    """One study chain (d131072) plus its notes write-up (r131072), as the paper run: 1 task at T=64 is answered per arm."""
    c = json.load(open("harvey/configs/single_wiki.json"))
    keep = {k: c["bed_cfg"][k] for k in ("artifact_reader", "reflect_extra")}
    c.update(
        run_name=name,
        outdir=outdir,
        notes=notes,
        workers={"cells": 1, "reflect": 1},
        grid={"n_ctx": 1, "n_q": 1, "seeds": 1, "arms": [f"d{P}", f"r{P}"], "t_budgets": [64]},
    )
    c["bed_cfg"] = {**keep, "tasks_file": "proactive/benchmarks/harveybench/tasks30.txt", **bed_cfg, **JUDGE}
    os.makedirs(f"{R}/configs", exist_ok=True)
    p = f"{R}/configs/{name}.json"
    json.dump(c, open(p, "w"), indent=1)
    print(p)


def writeup(chain):
    c = json.load(open(chain))
    art = (c.get("artifacts") or {}).get(str(P)) or ""
    if isinstance(art, dict):
        art = art.get("text") or art.get("memory") or json.dumps(art)
    if not art.strip():
        raise SystemExit(f"no write-up in {chain}")
    return art.strip() + "\n"


def notes_file(k):
    return f"{R}/notes_rounds/serial{X}_round{k:02d}.md"


kind = sys.argv[1] if len(sys.argv) > 1 else ""
if kind == "partitions":
    mids = sorted(os.listdir(f"{SRC}/matters"))
    subs = ("matters", "_txt") if os.environ.get("PARTITION_TXT") == "1" else ("matters",)
    for N in [int(v) for v in sys.argv[2:]] or ((8,) if X else (2, 4, 8)):
        if X:
            random.Random(f"{X}{N}").shuffle(mids)
        for i in range(N):
            root = f"{R}/partitions/N{N}{X}/p{i:02d}"
            if os.path.exists(f"{root}/.done"):
                continue
            for m in mids[i::N]:
                for sub in subs:
                    s, d = f"{SRC}/{sub}/{m}", f"{root}/dms/{sub}/{m}"
                    if os.path.isdir(s) and not os.path.exists(d):
                        shutil.copytree(
                            s, d, copy_function=os.link
                        )  # hard links: runs/ must be on the filesystem of data/
            if not os.path.lexists(f"{root}/tasks"):
                os.symlink(os.path.abspath(f"{DATA}/tasks"), f"{root}/tasks")
            open(f"{root}/matters.txt", "w").write("\n".join(mids[i::N]) + "\n")
            open(f"{root}/.done", "w").write("ok")
        print(f"N{N}{X} done", flush=True)
elif kind == "cfg":
    what, n = sys.argv[2], int(sys.argv[3])
    if what == "parallel":
        i = int(sys.argv[4])
        cfg(
            f"parallel{n}{X}_p{i:02d}",
            f"{R}/parallel{n}{X}/p{i:02d}",
            {"data": f"{R}/partitions/N{n}{X}/p{i:02d}"},
            f"parallel study: wiki-prompted {P:,}-token study of partition {i} of {n}, then notes",
        )
    elif what == "serial":
        cfg(
            f"serial{X}_round{n:02d}",
            f"{R}/serial{X}/round{n:02d}",
            {"data": DATA, "prior_artifacts": [notes_file(j) for j in range(1, n)]},
            f"serial study: round {n}, wiki-prompted {P:,}-token study of the whole store with the notes of rounds < {n} in its context, then notes",
        )
    else:
        raise SystemExit(f"cfg: unknown {what}")
elif kind == "round1":
    out = notes_file(1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out):
        from proactive.beds import make_bed
        from proactive.config import RunConfig
        from proactive.core.chain import artifact_now
        from proactive.core.transport import Ledger

        run = RunConfig("harvey/configs/single_wiki.json")
        tp = run.build_transport()
        bed = make_bed(run.bed_name, run.bed_cfg)
        os.makedirs(f"{R}/round1_writeup{X}/logs", exist_ok=True)
        led = Ledger(f"{R}/round1_writeup{X}/logs/calls.jsonl", max_out_tok=2000000)
        bed.bind(run, led)
        art = artifact_now(
            bed,
            {"tp": tp, "items": json.load(open(ROUND1))["items_at_r"][str(P)], "led": led},
            32768,
            f"artifact:dms:s{SEED}:r{P}:round1",
        )
        if not art.strip():
            raise SystemExit("empty round-1 write-up")
        open(out, "w").write(art.strip() + "\n")
    print(f"round 1 notes: {out}")
elif kind == "extract":
    k = int(sys.argv[2])
    a = writeup(f"{R}/serial{X}/round{k:02d}/chains/dms__s0.json")
    os.makedirs(os.path.dirname(notes_file(k)), exist_ok=True)
    open(notes_file(k), "w").write(a)
    print(f"round {k}: ~{len(a) // 4} tok")
elif kind == "compose":
    what, N = sys.argv[2], int(sys.argv[3])
    d = f"harvey/notes/{what}{N}{X}"
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    parts = []
    for j in range(N):
        if N == 1 or (what == "serial" and j == 0):
            a = open(notes_file(1)).read()
        else:
            a = writeup(
                f"{R}/parallel{N}{X}/p{j:02d}/chains/dms__s0.json"
                if what == "parallel"
                else f"{R}/serial{X}/round{j + 1:02d}/chains/dms__s0.json"
            )
        mids = (
            open(f"{R}/partitions/N{N}{X}/p{j:02d}/matters.txt").read().split()
            if what == "parallel" and N > 1
            else None
        )
        parts.append(
            (
                f"## Notes of study {j + 1} of {N} (matters {', '.join(mids)})"
                if mids
                else f"## Notes of study round {j + 1} of {N}"
            )
            + f"\n\n{a}"
        )
    if what == "parallel" and N > 1:
        head = f"The store was split into {N} groups of matters; {N} colleagues with the same tools each studied one group (131,072 generated tokens each) and wrote notes for you. All {N} notes follow."
    elif N > 1:
        head = f"{N} successive colleagues with the same tools studied the store (131,072 generated tokens each); each round read the earlier notes, explored further, and wrote its own notes. All {N} notes follow, in order."
    else:
        head = "A colleague with the same tools studied the store (131,072 generated tokens) and wrote notes for you. The notes follow."
    txt = HEAD_CTX.format(what=head) + "\n\n".join(parts)
    open(f"{d}/index.md", "w").write(txt)
    print(f"{what}{N}{X}: index ~{len(txt) // 4} tok")
else:
    raise SystemExit(__doc__)
