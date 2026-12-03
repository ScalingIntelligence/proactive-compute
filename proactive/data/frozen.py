from __future__ import annotations
import hashlib
import json
import os


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dirsig(root, skip=(".git", "__pycache__", "node_modules")):
    h = hashlib.sha256()
    n_files = total = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted((d for d in dns if d not in skip))
        for f in sorted(fns):
            p = os.path.join(dp, f)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            h.update(f"{os.path.relpath(p, root)}\x00{sz}\n".encode())
            n_files += 1
            total += sz
    return (h.hexdigest(), n_files, total)


def _rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load(dsdir, verify_env=False):
    man = json.load(open(f"{dsdir}/MANIFEST.json"))
    for fn in ("contexts.jsonl", "questions.jsonl"):
        want = man["sha256"][fn]
        got = sha256_file(f"{dsdir}/{fn}")
        if got != want:
            raise SystemExit(f"frozen dataset TAMPERED: {dsdir}/{fn} sha256 {got[:12]} != manifest {want[:12]}")
    ctxs = {r["ctx_id"]: r for r in _rows(f"{dsdir}/contexts.jsonl")}
    qs = _rows(f"{dsdir}/questions.jsonl")
    if len(ctxs) != man["counts"]["contexts"] or len(qs) != man["counts"]["questions"]:
        raise SystemExit(f"frozen dataset counts mismatch in {dsdir}")
    qids = set()
    for q in qs:
        if q["ctx_id"] not in ctxs:
            raise SystemExit(f"orphan question {q['q_id']} -> {q['ctx_id']}")
        if q["q_id"] in qids:
            raise SystemExit(f"duplicate q_id {q['q_id']}")
        qids.add(q["q_id"])
    if verify_env:
        for r in ctxs.values():
            env = r.get("env")
            if not env:
                continue
            if not os.path.exists(env["path"]):
                raise SystemExit(f"env missing: {env['path']}")
            if "sha256" in env and sha256_file(env["path"]) != env["sha256"]:
                raise SystemExit(f"env TAMPERED: {env['path']}")
            if "dirsig" in env and dirsig(env["path"])[0] != env["dirsig"]:
                raise SystemExit(f"env repo CHANGED since freeze: {env['path']}")
    return (ctxs, qs, man)


def leakage_audit(ctxs, qs, min_gold_len=6):
    q_in_ctx, gold_warn = ([], [])
    for q in qs:
        ctx = ctxs[q["ctx_id"]].get("context") or ""
        if not ctx:
            continue
        qt = (q["question"] or "").strip()
        if len(qt) >= 40 and qt in ctx:
            q_in_ctx.append(q["q_id"])
        g = str(q.get("gold") or "").strip()
        if len(g) >= min_gold_len and (not g.replace(".", "").isdigit()) and (g in ctx):
            gold_warn.append(q["q_id"])
    return {
        "question_in_context": len(q_in_ctx),
        "question_in_context_ids": q_in_ctx[:20],
        "gold_in_context_warn": len(gold_warn),
        "gold_in_context_ids": gold_warn[:20],
    }


def subset(dsdir, name):
    return json.load(open(f"{dsdir}/subsets/{name}.json"))


def items(dsdir, n_ctx, n_q, rng, subset_name=None, exclude=()):
    ctxs, qs, _ = load(dsdir)
    if subset_name:
        pick = subset(dsdir, subset_name)
        if len(pick) > n_ctx:
            raise SystemExit(f"subset {subset_name} has {len(pick)} contexts but n_ctx={n_ctx} (include-list rule)")
    else:
        ordered = sorted((c for c in ctxs if c not in set(exclude)))
        pick = rng.sample(ordered, min(n_ctx, len(ordered))) if rng else ordered[:n_ctx]
    by = {}
    for q in qs:
        by.setdefault(q["ctx_id"], []).append(q)
    out = []
    for cid in pick:
        for q in by.get(cid, [])[:n_q]:
            out.append(
                {
                    "ctx_id": cid,
                    "q_id": q["q_id"],
                    "question": q["question"],
                    "gold": q["gold"],
                    **(q.get("meta") or {}),
                }
            )
    return out
