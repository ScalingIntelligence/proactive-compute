"""Hierarchical summary of the Harvey LAB store (Section 6, 0.589 row): one reasoning-free call per matter, query-blind.
Each call reads the first W words of every document of the matter (W = min(400, 60000 // n_files)) from the plain-text mirror and
writes one index line and a page of at most 700 words. compose puts all 266 pages into harvey/notes/summary_l3/index.md, which
harvey/configs/hierarchical_summary.json gives the solver. The paper build cost $0.41 (6.2M input, 0.36M output tokens); the shipped
index.md is that build. Pages are resume-safe in harvey/notes/summary_pages/<matter>.md.
  python harvey/build_summary.py build [workers]      # needs OPENROUTER_API_KEY and the mirror from harvey/extract_txt.py
  python harvey/build_summary.py compose"""

import collections, json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

TXT = "data/harvey/dms/_txt"
OUT = "harvey/notes/summary_pages"
LED = "harvey/notes/summary_pages.ledger.jsonl"
MODEL, PROVIDER = "deepseek/deepseek-v4-flash-0731", "StreamLake"
W_MAX = 400
_lock = threading.Lock()


def call(prompt):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 24000,
        "temperature": 0,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "provider": {"order": [PROVIDER]},
    }
    last = None
    for i in range(6):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            if "error" in d:
                raise RuntimeError(str(d["error"])[:200])
            u = d.get("usage") or {}
            with _lock, open(LED, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "t": time.time(),
                            "in": u.get("prompt_tokens", 0),
                            "out": u.get("completion_tokens", 0),
                            "usd": u.get("cost"),
                            "provider": d.get("provider"),
                        }
                    )
                    + "\n"
                )
            return (d["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            last = e
            time.sleep(5 * (i + 1))
    raise last


def matters():
    by = collections.defaultdict(list)
    for root, _, files in os.walk(TXT):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), TXT)[: -len(".txt")]
            by[rel.split("/")[0]].append("matters/" + rel)
    return {m: sorted(v) for m, v in by.items()}


def page(mid, rels):
    W = min(W_MAX, W_MAX * 150 // max(1, len(rels)))
    parts = []
    for rel in rels:
        ws = open(f"{TXT}/{rel[len('matters/') :]}.txt", errors="replace").read().split()
        parts.append(f"--- {rel} ({len(ws)} words; first {min(W, len(ws))} shown) ---\n" + " ".join(ws[:W]))
    return (
        f"You are studying ONE matter of a law firm's document store before any question has been asked, to write its wiki page. "
        f"The reader is a colleague who will later be given ONE question about the firm's matters; it has tools over the store "
        f"(mounted read-only at /workspace/documents/matters/<matter-id>/<folder>/<file>) and can open any document itself, so write "
        f"what it could not cheaply find on its own. You see the first {W} words of each of the {len(rels)} documents of matter {mid}.\n\n"
        f"Write, in your own words, at most 700 words:\nLine 1: an index line for the matter, starting with '{mid}:' -- client, "
        f"counterparties, deal or engagement type, year, status.\nThen the page: the key executed documents and their paths, material "
        f"provisions, amounts, dates, people, and what is still unclear. Only facts supported by the shown text; write 'unclear' rather "
        f"than guess. Output the index line and the page only.\n\n=== DOCUMENTS ===\n"
        + "\n\n".join(parts)
        + "\n=== END ==="
    )


def build(workers):
    os.makedirs(OUT, exist_ok=True)
    by = matters()

    def one(mid):
        dst = f"{OUT}/{mid}.md"
        if os.path.exists(dst):
            return "skip"
        text = call(page(mid, by[mid]))
        if len(text.split()) < 40:  # empty page: no file, retried on the next build
            return "empty"
        if not text.startswith(mid):
            text = f"{mid}: " + text
        open(dst, "w").write(text.rstrip() + "\n<!-- reasoning:off -->\n")
        return "ok"

    with ThreadPoolExecutor(workers) as ex:
        print(dict(collections.Counter(ex.map(one, sorted(by)))))


def compose():
    ms = sorted(matters())
    pages = {m: open(f"{OUT}/{m}.md").read().strip() for m in ms if os.path.exists(f"{OUT}/{m}.md")}
    if not ms or len(pages) < len(ms):
        sys.exit(
            f"compose: {len(pages)} of {len(ms)} matter pages in {OUT}; run build until every matter has a page (index.md left unchanged)"
        )
    # The header is the one the paper's solver saw (it says "with reasoning"; the build ran with reasoning off).
    head = (
        "# Firm wiki (written before any question was asked)\n\nBuilt by an agent that studied each matter separately: it read the first "
        "few hundred words of every document of the matter and wrote one index line and one page for it, with reasoning, before any "
        "question was asked. The raw documents stay under /workspace/documents/matters/<matter-id>/; the wiki tells you where to look; "
        "confirm and quote from the documents.\n\n"
    )
    os.makedirs("harvey/notes/summary_l3", exist_ok=True)
    full = (
        head
        + f"## Matters ({len(pages)}): index line then page, one per matter\n\n"
        + "\n\n".join(f"### {m}\n{p}" for m, p in pages.items())
    )
    open("harvey/notes/summary_l3/index.md", "w").write(full)
    print(f"{len(pages)} pages, ~{len(full) // 4} tokens")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    elif sys.argv[1:] == ["compose"]:
        compose()
    else:
        sys.exit(__doc__)
