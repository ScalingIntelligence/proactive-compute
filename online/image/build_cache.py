import concurrent.futures as cf, json, os, subprocess, sys, time

lst, out = sys.argv[1], os.path.abspath(sys.argv[2])
entries = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip() and not l.startswith("#")]
env = {**os.environ, "HF_HOME": out, "TORCH_HOME": out + "/torch"}
os.environ.update(HF_HOME=out, TORCH_HOME=out + "/torch")
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(k, None)
os.makedirs(out + "/torch/hub/checkpoints", exist_ok=True)

LOAD = {
    "hf": "import sys;from transformers import AutoModel,AutoTokenizer;n=sys.argv[2];AutoModel.from_pretrained(n);AutoTokenizer.from_pretrained(n)",
    "timm": "import sys,timm;timm.create_model(sys.argv[2],pretrained=True)",
    "tv": "import sys,torchvision.models as m;a,w=sys.argv[2].split(':');m.get_model_weights(a)[w].get_state_dict(progress=False)",
}


def fetch(kind, name):
    if kind == "hf":
        from huggingface_hub import snapshot_download, list_repo_files

        ign = [
            "*.h5",
            "*.msgpack",
            "*.onnx",
            "*.ot",
            "*.tflite",
            "tf_model*",
            "flax_model*",
            "rust_model*",
            "onnx/*",
            "openvino/*",
            "coreml/*",
        ]
        if any(f.endswith(".safetensors") for f in list_repo_files(name)):
            ign += ["*.bin", "*.pt", "*.pth"]
        snapshot_download(name, ignore_patterns=ign)
    elif kind == "timm":
        import timm

        timm.create_model(name, pretrained=True)
    else:
        import torchvision.models as m

        a, w = name.split(":")
        m.get_model_weights(a)[w].get_state_dict(progress=False)


def verify(kind, name):
    r = subprocess.run(
        [sys.executable, "-c", LOAD[kind], "x", name],
        env={**env, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )
    return r.returncode == 0, r.stderr.strip().splitlines()[-1][:300] if r.returncode else ""


def one(e):
    kind, name = e
    rec = {"kind": kind, "name": name, "downloaded": False, "offline_ok": False, "error": ""}
    for k in range(3):
        try:
            fetch(kind, name)
            rec["downloaded"] = True
            break
        except Exception as ex:
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            time.sleep(5 * (k + 1))
    if rec["downloaded"]:
        rec["offline_ok"], err = verify(kind, name)
        rec["error"] = err
    print(("ok   " if rec["offline_ok"] else "FAIL ") + f"{kind:5s} {name} {rec['error']}", flush=True)
    return rec


with cf.ThreadPoolExecutor(4) as ex:
    recs = list(ex.map(one, entries))

size = int(subprocess.run(["du", "-sb", out], capture_output=True, text=True).stdout.split()[0])
bad = [r["name"] for r in recs if not r["offline_ok"]]
json.dump({"entries": recs, "bytes": size, "failed": bad}, open(out + "/manifest.json", "w"), indent=1)
print(f"{len(recs) - len(bad)}/{len(recs)} ok, {size / 1e9:.1f} GB, failed: {' '.join(bad)}")
sys.exit(1 if bad else 0)
