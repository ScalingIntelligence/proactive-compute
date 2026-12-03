"""Plain-text mirror of the Harvey LAB store, as the paper runs saw it: <src>/matters/<m>/<path> -> <dst>/_txt/<m>/<path>.txt
(.docx .pptx .xlsx .eml; no LLM). Usage: python3 harvey/extract_txt.py <upstream dms> data/harvey/dms
The size manifest goes beside <dst> (data/harvey/txt_manifest.json), not into the store the agents see."""

import os, sys, zipfile, re, json, email, html
from xml.etree import ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

SRC = os.path.join(sys.argv[1], "matters")
DST = os.path.join(sys.argv[2], "_txt")
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
}


def docx(p):
    z = zipfile.ZipFile(p)
    out = []
    for name in [n for n in z.namelist() if re.match("word/(document|header\\d*|footer\\d*|footnotes)\\.xml$", n)]:
        root = ET.fromstring(z.read(name))
        for para in root.iter("{%s}p" % NS["w"]):
            t = "".join((x.text or "" for x in para.iter("{%s}t" % NS["w"])))
            if t.strip():
                out.append(t)
    return "\n".join(out)


def pptx(p):
    z = zipfile.ZipFile(p)
    out = []
    for name in sorted((n for n in z.namelist() if re.match("ppt/slides/slide\\d+\\.xml$", n))):
        root = ET.fromstring(z.read(name))
        out.append("--- " + name.split("/")[-1])
        for para in root.iter("{%s}p" % NS["a"]):
            t = "".join((x.text or "" for x in para.iter("{%s}t" % NS["a"])))
            if t.strip():
                out.append(t)
    return "\n".join(out)


def xlsx(p):
    z = zipfile.ZipFile(p)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.iter("{%s}si" % NS["s"]):
            ss.append("".join((x.text or "" for x in si.iter("{%s}t" % NS["s"]))))
    out = []
    for name in sorted((n for n in z.namelist() if re.match("xl/worksheets/sheet\\d+\\.xml$", n))):
        root = ET.fromstring(z.read(name))
        out.append("--- " + name.split("/")[-1])
        for row in root.iter("{%s}row" % NS["s"]):
            cells = []
            for c in row.iter("{%s}c" % NS["s"]):
                v = c.find("{%s}v" % NS["s"])
                t = c.get("t")
                if v is None:
                    isel = c.find("{%s}is" % NS["s"])
                    cells.append(
                        "".join((x.text or "" for x in isel.iter("{%s}t" % NS["s"]))) if isel is not None else ""
                    )
                    continue
                cells.append(
                    ss[int(v.text)]
                    if t == "s" and v.text and v.text.isdigit() and (int(v.text) < len(ss))
                    else v.text or ""
                )
            if any(cells):
                out.append("\t".join(cells))
    return "\n".join(out)


def eml(p):
    m = email.message_from_bytes(open(p, "rb").read())
    hdr = [f"{k}: {m.get(k)}" for k in ("From", "To", "Cc", "Date", "Subject") if m.get(k)]
    body = []
    for part in m.walk():
        ct = part.get_content_type()
        if ct in ("text/plain", "text/html") and (not part.get_filename()):
            try:
                t = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "replace")
            except Exception:
                continue
            if ct == "text/html":
                t = html.unescape(re.sub("<[^>]+>", " ", t))
            body.append(t)
        elif part.get_filename():
            body.append(f"[attachment: {part.get_filename()}]")
    return "\n".join(hdr) + "\n\n" + "\n".join(body)


H = {".docx": docx, ".pptx": pptx, ".xlsx": xlsx, ".eml": eml}


def one(rel):
    src = os.path.join(SRC, rel)
    ext = os.path.splitext(rel)[1].lower()
    dst = os.path.join(DST, rel + ".txt")
    try:
        t = H[ext](src)
    except Exception as e:
        t = f"[extract error: {e}]"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(t)
    return (rel, len(t), len(t) // 4, t.startswith("[extract error"))


if __name__ == "__main__":
    rels = [
        os.path.relpath(os.path.join(r, f), SRC)
        for r, _, fs in os.walk(SRC)
        for f in fs
        if os.path.splitext(f)[1].lower() in H
    ]
    print(len(rels), "files", flush=True)
    man = {}
    err = 0
    with ProcessPoolExecutor(8) as ex:
        for i, (rel, ch, tok, bad) in enumerate(ex.map(one, rels, chunksize=16)):
            man[rel] = {"chars": ch, "tok_est": tok}
            err += bad
            if i % 1000 == 0:
                print(i, flush=True)
    json.dump(man, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "txt_manifest.json"), "w"))
    tot = sum((v["tok_est"] for v in man.values()))
    print("done; files", len(man), "est tokens", tot, "errors", err)
