from __future__ import annotations
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tarfile
import threading
import zlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from .beds import make_bed
from .config import RunConfig
from .core import cell, chain
from .core.transport import BudgetExceeded, Ledger

_FREEZE_SKIP = ("__pycache__", "/runs/", "/.git/", "/upstream/", "/benchmarks/interactive/", "/benchmarks/mlebench/")
_FREEZE_MAX_FILE = 2000000


def _freeze(run):
    tgz = f"{run.outdir}/code_frozen.tgz"
    if not os.path.exists(tgz):
        pkg = os.path.dirname(os.path.abspath(__file__))

        def _keep(ti):
            name = "/" + ti.name.replace(os.sep, "/") + "/"
            if any((s in name for s in _FREEZE_SKIP)):
                return None
            return None if ti.isfile() and ti.size > _FREEZE_MAX_FILE else ti

        with tarfile.open(tgz, "w:gz") as t:
            t.add(pkg, arcname="proactive", filter=_keep)
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))
        ).stdout.strip()
    except Exception:
        rev = None
    return rev


def _estimate(run, n_items, n_ctxs):
    chains_out = n_ctxs * run.seeds * run.max_r
    arts_out = n_ctxs * run.seeds * len(run.r_arms) * 2500
    n_cells = n_items * run.seeds * len(run.arms) * len(run.t_budgets)
    solve_out = n_items * run.seeds * len(run.arms) * sum(run.t_budgets)
    out_tok = chains_out + arts_out + solve_out
    in_tok = (n_ctxs * run.seeds * 8 + n_cells * 3) * 20000
    p = run.price
    usd = (out_tok * p["out"] + in_tok * 0.4 * p["in"] + in_tok * 0.6 * p["cached"]) / 1000000.0
    return {
        "cells": n_cells,
        "est_out_tok": out_tok,
        "est_in_tok": in_tok,
        "est_usd": round(usd, 2),
        "assumptions": "8 seg/chain, 3 seg/solve, 20k in/seg, 60% cached; tool-heavy beds exceed this -- smoke first",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run = RunConfig(a.config)
    if a.smoke:
        run.n_ctx, run.n_q = (1, 2)
        run.seed_list = run.seed_list[:1]  # the study and cell loops iterate seed_list, not seeds
        run.seeds = 1
        run.r_arms = run.r_arms[-1:]
        run.direct_arms = run.direct_arms[-1:]
        run.t_budgets = run.t_budgets[:1]
        run.arms = [
            x
            for x in run.arms
            if x in ("none", "neutral")
            or not (x[0] in "rdp" and x[1:].split("x")[0].isdigit())
            or int(x[1:].split("x")[0]) in run.r_arms + run.direct_arms
        ]
        run.outdir = run.outdir.rstrip("/") + "_smoke"
    bed = make_bed(run.bed_name, run.bed_cfg)
    missing = [
        a
        for a in run.arms
        if a not in ("none", "neutral")
        and (not (a[0] in "rdp" and a[1:].split("x")[0].isdigit()))
        and (a not in bed.static_arms())
    ]
    if missing:
        raise SystemExit(f"bed {bed.name} provides no static arm {missing} (static_arms={list(bed.static_arms())})")
    if run.r_arms and (not bed.artifact_reader):
        raise SystemExit(f"bed {bed.name} does not enable r arms (no artifact_reader); config asks for r{run.r_arms}")
    if bed.asymmetric and (not run.acknowledge_asymmetric):
        raise SystemExit(
            f'bed {bed.name} is an ASYMMETRIC construct (closed-book regime). Set "acknowledge_asymmetric": true in the config; results will carry the label and need the open-book control (see the paper).'
        )
    if "neutral" in run.arms and (not run.neutral_target_tok):
        raise SystemExit(
            "arms include 'neutral' but budgets.neutral_target_tok is unset. Set it to the bed's measured top-arm artifact size (from the smoke) -- an unmatched neutral silently rigs the presence control."
        )
    rng = random.Random(0)
    items = bed.items(run.n_ctx, run.n_q, rng)
    run.first_question = {}
    for it in items:
        run.first_question.setdefault(it["ctx_id"], it["question"])
    ctxs = sorted({i["ctx_id"] for i in items})
    est = _estimate(run, len(items), len(ctxs))
    print(
        f"[{bed.name}] {len(items)} items / {len(ctxs)} contexts; arms={run.arms} T={run.t_budgets} seeds={run.seeds}"
    )
    print(f"  projection: {json.dumps(est)}", flush=True)
    if a.dry_run:
        return
    os.makedirs(run.outdir, exist_ok=True)
    tp = run.build_transport()
    helper = bool(os.environ.get("HELPER") or os.environ.get("CELL_SHARD"))
    n_stale = 0
    for c in glob.glob(f"{run.outdir}/cells/*.json.claim"):
        try:
            if time.time() - os.path.getmtime(c) > cell.CLAIM_STALE_S:
                os.unlink(c)
                n_stale += 1
        except OSError:
            pass
    if n_stale:
        print(f"[{bed.name}] dropped {n_stale} stale cell claims", flush=True)
    led_name = f"calls.helper.{os.getpid()}.jsonl" if helper else "calls.jsonl"
    led = Ledger(f"{run.outdir}/logs/{led_name}", max_out_tok=run.max_out_tok)
    bed.bind(run, led)
    rev = _freeze(run)
    meta = {
        "schema": 2,
        "runner": "proactive",
        "run_name": run.run_name,
        "bed": bed.name,
        "asymmetric_construct": bool(bed.asymmetric),
        "encoder": run.encoder,
        "git_rev": rev,
        "config": run.raw,
        "transport": tp.resolved(),
        "arms": run.arms,
        "t_budgets": run.t_budgets,
        "prompt_variant": run.prompt_variant,
        "seeds": run.seeds,
        "n_contexts": len(ctxs),
        "n_items": len(items),
        "contexts": ctxs,
        "projection": est,
        "argv": sys.argv,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    meta_name = f"meta.helper.{os.getpid()}.json" if helper else "meta.json"
    json.dump(meta, open(f"{run.outdir}/{meta_name}", "w"), indent=2)
    arts = {}
    stop = threading.Event()
    t0 = time.time()

    def one(job):
        seed, ctx = job
        if stop.is_set():
            return None
        if os.environ.get("CELL_SHARD"):
            cp = f"{run.outdir}/chains/{ctx}__s{seed}.json"
            ch = json.load(open(cp)) if os.path.exists(cp) else {}
            have = set(ch.get("items_at_r") or {})
            out = {(ctx, seed, "none"): ""} if "none" in run.arms else {}
            out.update({(ctx, seed, f"d{r}"): "" for r in run.direct_arms if str(r) in have})
            # r arms read the study's written artifact from the chain
            arts_c = ch.get("artifacts") or {}
            out.update({(ctx, seed, f"r{r}"): arts_c[str(r)] for r in run.r_arms if arts_c.get(str(r))})
            return out or None
        for redraw in range(3):
            try:
                ch = chain.reflect_chain(bed, ctx, seed, run, led)
            except BudgetExceeded as e:
                stop.set()
                print("!! BUDGET STOP during reflect:", e, flush=True)
                return None
            if ch.get("ok") and "trace_tok" in ch and (not ch.get("error")):
                break
            print(
                f"  reflect {ctx} s{seed}: DISCARDED (redraw {redraw + 1}/3) -- {str(ch.get('error'))[:200]}",
                flush=True,
            )
        else:
            return None
        out = {}
        for r in run.r_arms:
            out[ctx, seed, f"r{r}"] = (ch.get("artifacts") or {}).get(str(r), "")
        for r in run.direct_arms:
            out[ctx, seed, f"d{r}"] = ""
        for a in run.arms:
            if a.startswith("p"):
                out[ctx, seed, a] = ""
        out[ctx, seed, "none"] = ""
        for a, txt in bed.static_arms().items():
            if a in run.arms:
                out[ctx, seed, a] = txt
        if "neutral" in run.arms:
            out[ctx, seed, "neutral"] = chain.neutral_block(seed, run, led, run.neutral_target_tok)["artifact"]
        print(
            f"  reflect {ctx} s{seed}: delivered={ch['trace_tok']}/{run.max_r} segs={ch['n_segments']} stalled={ch['stalled']} reasoning={ch['reasoning_tok']} queries={ch['reflect_tool_calls']} dropped={ch['dropped_calls']}",
            flush=True,
        )
        return out

    jobs = [(s, c) for s in run.seed_list for c in ctxs]
    if os.environ.get("STUDY_ONLY"):
        os.makedirs(f"{run.outdir}/chains", exist_ok=True)
        json.dump([f"{c}__s{s}.json" for s, c in jobs], open(f"{run.outdir}/chains/_expected.json", "w"))
    if run.max_r:
        with ThreadPoolExecutor(max_workers=min(run.reflect_workers, len(jobs))) as ex:
            try:
                for res in ex.map(one, jobs):
                    if res:
                        arts.update(res)
            except KeyboardInterrupt:
                stop.set()
                ex.shutdown(wait=False, cancel_futures=True)
                raise
        if stop.is_set():
            return
    else:
        arts = {(c, s, "none"): "" for s, c in jobs}
        for a, txt in bed.static_arms().items():
            arts.update({(c, s, a): txt for s, c in jobs if a in run.arms})
    have = {(k[0], k[1]) for k in arts}
    lost = sorted({c for s, c in jobs if (c, s) not in have})
    n_ok = sum((c, s) in have for s, c in jobs)  # count (context, seed) studies, not contexts
    print(
        f"[{bed.name}] reflect done in {time.time() - t0:.0f}s; chains ok {n_ok}/{len(jobs)}; ledger={json.dumps(led.status())}",
        flush=True,
    )
    if os.environ.get("STUDY_ONLY"):
        sys.exit(1 if lost else 0)
    pq = getattr(bed, "per_question_memory", None)

    def mem(it, arm, seed):
        t = pq(arm, it) if pq else None
        return arts[it["ctx_id"], seed, arm] if t is None else t

    grid = [
        (it, arm, mem(it, arm, seed), t, seed)
        for seed in run.seed_list
        for it in items
        for arm in run.arms
        for t in run.t_budgets
        if pq or (it["ctx_id"], seed, arm) in arts
    ]
    n_grid = len(grid)  # real cell count: d arms past a chain's reached length are not queued
    if lost:
        print(f"[{bed.name}] no chain for {lost}: their cells are left open", flush=True)
    shard = os.environ.get("CELL_SHARD")
    if shard:
        i, m = (int(x) for x in shard.split("/"))
        grid = [j for j in grid if zlib.crc32(cell.shard_key(j[0], j[1], j[3], j[4]).encode()) % m == i]
    if helper:
        grid.reverse()
    print(f"[{bed.name}] {len(grid)} cells queued" + (" (HELPER, reversed)" if helper else ""), flush=True)
    done = fail = 0
    lk = threading.Lock()
    val = {"fill_sum": 0.0, "fill_n": 0, "stalled": 0, "skipped": 0, "answer_rtok_viol": 0, "tool_calls_by_arm": {}}

    def work(j):
        if stop.is_set():
            return None
        it, arm, art, t, seed = j
        cl = cell.claim(run, it, arm, t, seed)
        if cl is None:
            return {"skipped": True}
        try:
            return cell.run_cell(bed, it, arm, art, t, seed, run, led)
        except BudgetExceeded as e:
            stop.set()
            print("!! BUDGET STOP:", e, flush=True)
            return None
        except Exception as e:
            return cell.failed_cell(run, it, arm, t, seed, e)
        finally:
            cell.release(cl)

    def run_pass(todo):
        nonlocal done, fail
        with ThreadPoolExecutor(max_workers=run.cell_workers) as ex:
            try:
                futs = [ex.submit(work, j) for j in todo]
                for f in as_completed(futs):
                    rec = f.result()
                    if rec and rec.get("skipped"):
                        with lk:
                            val["skipped"] += 1
                        continue
                    with lk:
                        done += 1
                        if rec is None or not rec.get("ok"):
                            fail += 1
                        if rec:
                            t = rec.get("test_budget") or 0
                            d = rec.get("test_think_tok")
                            if t and d is not None:
                                val["fill_sum"] += min(1.0, d / t)
                                val["fill_n"] += 1
                            if rec.get("think_stalled"):
                                val["stalled"] += 1
                            if (rec.get("answer_rtok") or 0) > 0:
                                val["answer_rtok_viol"] += 1
                            ta = val["tool_calls_by_arm"].setdefault(rec.get("arm"), [0, 0])
                            ta[0] += rec.get("tool_calls") or 0
                            ta[1] += 1
                        if done % 20 == 0 or done == len(grid):
                            el = time.time() - t0
                            st = led.status()
                            fill = val["fill_sum"] / val["fill_n"] if val["fill_n"] else None
                            hb = {
                                "bed": bed.name,
                                "cells_done": done,
                                "cells_total": len(grid),
                                "cells_failed": fail,
                                "elapsed_s": round(el),
                                "eta_s": round(el / max(1, done) * (len(grid) - done)),
                                "fill_mean": round(fill, 4) if fill is not None else None,
                                "think_stalled": val["stalled"],
                                "answer_rtok_viol": val["answer_rtok_viol"],
                                "tool_calls_mean_by_arm": {
                                    k: round(v[0] / v[1], 2) for k, v in val["tool_calls_by_arm"].items() if v[1]
                                },
                                "cost_usd": led.cost_usd(run.price),
                                **st,
                                "ts": time.strftime("%H:%M:%S"),
                            }
                            json.dump(hb, open(f"{run.outdir}/logs/heartbeat.json", "w"), indent=2)
                            print(
                                f"  [{bed.name}] {done}/{len(grid)} fail={fail} fill={hb['fill_mean']} stall={val['stalled']} out={st['out_tok']} (~${hb['cost_usd']}) eta={hb['eta_s']}s",
                                flush=True,
                            )
            except KeyboardInterrupt:
                stop.set()
                ex.shutdown(wait=False, cancel_futures=True)
                raise

    todo = grid
    for _ in range(8):
        run_pass(todo)
        if stop.is_set():
            break
        todo = [j for j in grid if not cell.is_done(run, j[0], j[1], j[3], j[4])]
        if not todo:
            break
        print(f"  [{bed.name}] {len(todo)} cells still open (skipped={val['skipped']}); waiting on peers", flush=True)
        time.sleep(30)
    zev = len(tp.zero_effort_violations)
    print(
        f"[{bed.name}] DONE cells={done} failed={fail} zero_effort_violations={zev} ledger={json.dumps(led.status())}",
        flush=True,
    )
    left = [j for j in grid if not cell.is_done(run, j[0], j[1], j[3], j[4])]
    json.dump(
        {
            **meta,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cells_done": done,
            "cells_failed": fail,
            "grid_cells": n_grid,
            "lost_chains": len(lost),
            "zero_effort_violations": zev,
            "ledger": led.status(),
            "cost_usd": led.cost_usd(run.price),
        },
        open(f"{run.outdir}/meta.json", "w"),
        indent=2,
    )
    if left:
        sys.exit(3)


if __name__ == "__main__":
    main()
