import os, sys, hashlib, importlib.util, shutil, zipfile, random
from pathlib import Path
import mlebench

HERE = os.path.dirname(os.path.abspath(__file__))
MLB = os.path.dirname(mlebench.__file__)
# Grouped train/test split: no document's clean page is in both. It REPLACES mlebench's random split in <data>/denoising-dirty-documents/prepared/,
# the directory agent.py reads (the paper's data was built this way; checked by data_manifest.md5).
N_TEST_DOCS = 12
root = Path(os.environ.get("AG_DATA_ROOT") or os.path.join(HERE, "data")) / "denoising-dirty-documents"
raw = root / "raw"
out = root / "prepared"
spec = importlib.util.spec_from_file_location(
    "denoise_prepare", os.path.join(MLB, "competitions", "denoising-dirty-documents", "prepare.py")
)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
missing = [z for z in ("train.zip", "train_cleaned.zip") if not (raw / z).is_file()]
if missing:
    sys.exit(
        f"{raw}: missing {missing}; run `mlebench prepare -c denoising-dirty-documents` first (nothing was changed)"
    )
if out.exists():
    shutil.rmtree(out)
pub, pri = (out / "public", out / "private")
pub.mkdir(parents=True)
pri.mkdir(parents=True)
with zipfile.ZipFile(raw / "train.zip") as z:
    z.extractall(pub)
with zipfile.ZipFile(raw / "train_cleaned.zip") as z:
    z.extractall(pub)
imgs = sorted((pub / "train").glob("*.png"))
groups = {}
for p in imgs:
    groups.setdefault(hashlib.md5(open(pub / "train_cleaned" / p.name, "rb").read()).hexdigest(), []).append(p.name)
docs = sorted(groups.values(), key=lambda g: g[0])
print(f"{len(imgs)} scans, {len(docs)} documents, scans/doc {sorted(set((len(g) for g in docs)))}")
rng = random.Random(0)
order = docs[:]
rng.shuffle(order)
test_docs = order[:N_TEST_DOCS]
test = {rng.choice(g) for g in test_docs}
drop = {n for g in test_docs for n in g} - test
(pub / "test").mkdir()
(pri / "train_cleaned").mkdir()
for name in test:
    shutil.move(pub / "train" / name, pub / "test" / name)
    shutil.move(pub / "train_cleaned" / name, pri / "train_cleaned" / name)
for name in drop:
    os.remove(pub / "train" / name)
    os.remove(pub / "train_cleaned" / name)
import pandas as pd

answers = pd.concat([prep.to_df(p) for p in sorted((pri / "train_cleaned").glob("*.png"))])
answers.to_csv(pri / "answers.csv", index=False)
shutil.rmtree(pri / "train_cleaned")
sub = answers.copy()
sub["value"] = 1
sub.to_csv(pub / "sampleSubmission.csv", index=False)
shutil.copy(os.path.join(MLB, "competitions", "denoising-dirty-documents", "description.md"), pub / "description.md")
test_hashes = {h for h, g in groups.items() if any((n in test for n in g))}
pub_hashes = {hashlib.md5(open(p, "rb").read()).hexdigest() for p in (pub / "train_cleaned").glob("*.png")}
assert not test_hashes & pub_hashes, "a test document's clean page is in public/train_cleaned"
assert len(test_hashes) == len(test), "two test scans share a document"
print(
    "train",
    len(list((pub / "train").glob("*.png"))),
    "train_cleaned",
    len(list((pub / "train_cleaned").glob("*.png"))),
    "test",
    len(list((pub / "test").glob("*.png"))),
    "dropped",
    len(drop),
    "answers rows",
    len(answers),
)
