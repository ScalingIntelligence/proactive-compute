"""One MLE-bench session with a shell agent. The agents differ ONLY in what the agent may do while a command runs.

  reactive            the command runs to completion (or the command timeout), then the agent gets its next turn
  proactive_uncapped  every command starts as a job; if it ends within AG_FG s it is returned like a foreground result. A job still running after AG_FG s
                      becomes the one background job and the agent keeps working; a further command that outlives AG_FG s while it runs blocks the agent
  proactive_1k | proactive_4k | proactive_16k   proactive_uncapped plus a proactive budget P (1000 | 4000 | 16000 completion tokens) per wait: once the model
                      has spent P tokens since the oldest running background job started, the next model call is held until all background jobs end (like reactive)

Every session runs its full wall (AG_WALL_S); a watchdog thread enforces each job's deadline (AG_CMD_TIMEOUT) and the session end.
Usage: agent.py COMP ARM SEED     (agent.py --selftest for the parser/trim checks)
Required env: AG_WALL_S, AG_CMD_TIMEOUT, AG_MEM_GB, AG_GPU_ID ("" = no GPU flag; index or MIG UUID), AG_MODEL, AG_BASE_URL, AG_EXTRA_JSON, AG_HF_CACHE.
Optional env: AG_RUN, AG_RUNTIME (docker | apptainer), AG_IMAGE, AG_SIF, AG_WORK_ROOT, AG_RUN_ROOT, AG_DATA_ROOT, AG_DATA_CACHE, AG_FG (30), AG_THREADS (4),
     AG_GPU, AG_CTX_MAX (default: served max_model_len - AG_REPLY_TOK - 8192, else 120000), AG_REPLY_TOK (32768), AG_KEY_ENV, AG_CGROUP_PARENT, AG_SNAP_S (10), AG_DISK_GB (300), AG_DISK_S (60), AG_ALLOW_NO_CGROUP (1 = run without AG_CGROUP_PARENT), AG_SCRIPT (test replies)."""

import fcntl, hashlib, io, json, os, random, re, shutil, signal, stat, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.environ.get
REQ = (
    "AG_WALL_S",
    "AG_CMD_TIMEOUT",
    "AG_MEM_GB",
    "AG_GPU_ID",
    "AG_MODEL",
    "AG_BASE_URL",
    "AG_EXTRA_JSON",
    "AG_HF_CACHE",
)
RUN = E("AG_RUN", "smoke")
W = int(E("AG_WALL_S") or 0)
CT = int(E("AG_CMD_TIMEOUT") or 0)
FG = int(E("AG_FG", "30"))
SNAP_S = float(E("AG_SNAP_S", "10"))
DISK_GB = float(E("AG_DISK_GB", "300"))
DISK_S = float(E("AG_DISK_S", "60"))
THREADS = E("AG_THREADS", "4")
MEM_GB = E("AG_MEM_GB", "")
GPU_NAME = E("AG_GPU", "B200 (192 GB)")
CTX_ENV = E("AG_CTX_MAX", "")
CTX_MAX = int(CTX_ENV or "120000")
MODEL = E("AG_MODEL", "")
BASE_URL = E("AG_BASE_URL", "")
KEY = E(E("AG_KEY_ENV", "OPENROUTER_API_KEY"), "EMPTY")
EXTRA = json.loads(E("AG_EXTRA_JSON") or "{}")
REPLY_TOK = int(E("AG_REPLY_TOK", "32768"))
SCRIPT = json.load(open(E("AG_SCRIPT"))) if E("AG_SCRIPT") else None
RUNTIME = E("AG_RUNTIME", "docker")
IMAGE = E("AG_IMAGE", "mlebench-env")
GPU_ID = E("AG_GPU_ID", "")
HF_CACHE = E("AG_HF_CACHE", "")
CGROUP = E("AG_CGROUP_PARENT", "")
NET = "no internet access (pip install does not work); pretrained weights come only from the local cache (list it with `ls /hf/hub /hf/torch/hub/checkpoints`; load by name with transformers/timm/torchvision)"
OUT_HEAD, OUT_TAIL, MAX_CSV, MAX_OUT = 1000, 3000, 200 * 2**20, 64 * 2**20
MAXJ = dict(reactive=0, proactive_uncapped=1, proactive_1k=1, proactive_4k=1, proactive_16k=1)
PBUD = dict(proactive_1k=1000, proactive_4k=4000, proactive_16k=16000)
NUDGE_KEY = dict(
    reactive="blocking",
    proactive_uncapped="free1",
    proactive_1k="free1_p1k",
    proactive_4k="free1_p4k",
    proactive_16k="free1_p16k",
)  # nudge RNG seed keys of the paper run (keeps the nudge order)

SYSTEM = """You are solving a Kaggle-style machine learning competition offline (MLE-bench). Train a model and write its predictions for the test set to /home/submission/submission.csv. Only that file is graded, with the competition metric, as it is when the session ends. Do not hand-label the test data.

Environment
- A shell in /home with data/ (the competition files and description.md, read-only), submission/ and working/ (your files).
- {th} CPU cores, {mem} GB RAM, one NVIDIA {gpu} GPU, and {net}. Python 3.11 with torch 2.7 (CUDA 12.8), transformers, timm, scikit-learn, lightgbm, xgboost, catboost, sentence-transformers, librosa, opencv, nltk and spaCy (en_core_web_sm) is installed. pip does not work.
- `validate` checks the format of submission/submission.csv. It does not give a score.
- This conversation holds about {ctx} tokens; older turns are dropped, so keep notes in working/NOTES.md.

How you act
End every reply with exactly one ```bash block. Only that block is executed. A process started with `&` or nohup is killed when its command ends.
{mode}"""
JOBCTL = "Job control, as a bash block with only that line: `wait` blocks until a job finishes; `out N` shows the output of job N so far; `kill N` stops job N."
MODE = {
    "reactive": "The command runs to completion before your next turn (at most {ct:g} min; then it is killed). You then receive its exit code and output "
    "(the first {h} and last {t} bytes).",
    "proactive": "Every command starts as a job (at most {ct:g} min; then it is killed). If it finishes within {fg} s you receive its exit code and output "
    "(the first {h} and last {t} bytes) at once. Otherwise it keeps running in the background and you get your next turn immediately, so you can keep "
    "working while it runs: run other commands, inspect data, or write and test your next script. At most 1 job runs in the background at a time, and "
    "it shares the CPUs and the GPU with your other commands; while it runs, a further command that takes longer than {fg} s blocks your turn until it ends. "
    "Every message lists the running job and delivers the results of jobs that finished.\n" + JOBCTL,
}
NUDGES = [
    "[Job {k} is still running. Keep working.]",
    "[Job {k} is still running. Use the time: look at the data again, or plan and write your next experiment.]",
    "[Job {k} has not finished. Continue working on the competition while it runs.]",
    "[Job {k} is still running. Check its progress with `out {k}`, or prepare what comes next.]",
    "[Job {k} is still running. Think about what could improve your score and start on it.]",
    "[Job {k} is still running. Review your code and notes for mistakes, or test your next idea on a small sample.]",
]
modekey = lambda arm: "proactive" if arm.startswith("proactive") else arm
FIRST = "# Competition description (data/description.md)\n{desc}\n\nYour session starts now."
VALIDATE = r"""#!/opt/conda/envs/agent/bin/python
import sys, pandas as pd
f = sys.argv[1] if len(sys.argv) > 1 else "/home/submission/submission.csv"; sample = pd.read_csv("/home/data/SAMPLE")
try: s = pd.read_csv(f)
except Exception as e: print(f"INVALID: cannot read {f}: {e}"); sys.exit(1)
errs = []
if list(s.columns) != list(sample.columns): errs.append(f"columns {list(s.columns)} != expected {list(sample.columns)}")
if len(s) != len(sample): errs.append(f"{len(s)} rows != expected {len(sample)}")
elif set(s[s.columns[0]].astype(str)) != set(sample[sample.columns[0]].astype(str)): errs.append("ids differ from the sample submission")
if s.isna().any().any(): errs.append("contains NaN")
print("Submission is valid." if not errs else "INVALID: " + "; ".join(errs)); sys.exit(1 if errs else 0)
"""
TRIM_NOTE = "\n\n[The oldest turns of this session were dropped to fit the context. Your files are unchanged; re-read working/NOTES.md.]"
BUILTIN = re.compile(r"(wait|jobs|out\s+(\d+)|kill\s+(\d+))")


class Over(Exception):
    pass


def bash_blocks(text):
    """Closed ```bash blocks; a fence is a line that is exactly ``` (or ```bash / ```sh to open), so a ``` inside a heredoc line is not one."""
    out, opened, buf = [], False, []
    for line in (text or "").split("\n"):
        s = line.strip()
        if not opened:
            if re.search(r"(^|\s)```(bash|sh)$", s):
                opened = True
                buf = []
        elif s == "```":
            out.append("\n".join(buf).strip())
            opened = False
        else:
            buf.append(line)
    return out


def ht(path):
    n = os.path.getsize(path)
    with open(path, "rb") as f:
        if n <= OUT_HEAD + OUT_TAIL:
            return f.read().decode(errors="replace")
        h = f.read(OUT_HEAD).decode(errors="replace")
        f.seek(n - OUT_TAIL)
        t = f.read().decode(errors="replace")
    return h + f"\n... [{n - OUT_HEAD - OUT_TAIL} bytes omitted] ...\n" + t


def trim_messages(messages, first):
    """Drop the oldest turns so that about half of the conversation (by characters) remains; system and first user message stay. Returns (turns, characters) dropped."""
    body = messages[2:]
    total = sum(len(m["content"]) for m in body)
    k = gone = 0
    while k < len(body) - 2 and (gone < total / 2 or body[k]["role"] != "assistant"):
        gone += len(body[k]["content"])
        k += 1
    messages[1]["content"] = first + TRIM_NOTE
    del messages[2 : 2 + k]
    return k, gone


def chat(messages, i, mt):
    if SCRIPT is not None:
        return (SCRIPT[i] if i < len(SCRIPT) else None), "", {}, None
    body = dict(model=MODEL, messages=messages, max_tokens=mt, **EXTRA)
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    lat = round(time.time() - t, 2)
    if d.get("error") or not d.get("choices"):
        raise RuntimeError(str(d.get("error") or d)[:300])
    m = d["choices"][0]["message"]
    return (
        m.get("content") or "",
        m.get("reasoning") or m.get("reasoning_content") or "",
        {**(d.get("usage") or {}), "_finish": d["choices"][0].get("finish_reason")},
        lat,
    )


def check_models():
    """Assert CTX_MAX + REPLY_TOK fits the served context window when the endpoint reports it. Returns the window (or None)."""
    try:
        with urllib.request.urlopen(
            urllib.request.Request(BASE_URL + "/models", headers={"Authorization": "Bearer " + KEY}), timeout=30
        ) as r:
            d = json.loads(r.read())
        ms = d.get("data") or []
        m = next((x for x in ms if x.get("id") == MODEL), ms[0] if ms else {})
        lim = m.get("max_model_len")
    except Exception as e:
        print(f"models check skipped: {e!r}"[:200], flush=True)
        return None
    global CTX_MAX
    if lim and not CTX_ENV:
        CTX_MAX = int(lim) - REPLY_TOK - 8192
    assert lim is None or CTX_MAX + REPLY_TOK <= lim, (
        f"CTX_MAX {CTX_MAX} + REPLY_TOK {REPLY_TOK} > served max_model_len {lim}"
    )
    return lim


SHORT = {  # short task names used in log file names; other tasks keep their full name
    "us-patent-phrase-to-phrase-matching": "patent",
    "learning-agency-lab-automated-essay-scoring-2": "essay",
    "plant-pathology-2020-fgvc7": "plant",
    "tweet-sentiment-extraction": "tweet",
}


class Task:
    """One competition, straight from MLE-bench's own registry: description, public files, sample submission, private answers, grader and
    medal thresholds. Data layout: <AG_DATA_ROOT>/<competition>/prepared/{public,private}, as `mlebench prepare` writes it."""

    def __init__(self, comp):
        import pandas as pd
        from pathlib import Path
        from mlebench.registry import registry
        from mlebench.utils import load_answers

        c = registry.set_data_dir(Path(E("AG_DATA_ROOT") or os.path.join(HERE, "mle", "data"))).get_competition(comp)
        lb = pd.read_csv(c.leaderboard)
        assert c.public_dir.is_dir() and c.answers.is_file(), f"prepared data missing for {comp}: {c.public_dir}"
        self.public, self.sample, self.desc, self.answers = (
            str(c.public_dir),
            c.sample_submission.name,
            c.description,
            load_answers(c.answers),
        )
        self.grade, self.minimize, self.metric, self.short = (
            c.grader.grade_fn,
            bool(c.grader.is_lower_better(lb)),
            c.grader.name,
            SHORT.get(comp, comp),
        )
        rk = c.grader.rank_score(None, lb)
        self.thresholds = {k: float(rk[k + "_threshold"]) for k in ("gold", "silver", "bronze", "median")}


def node_data(task, comp):
    """The public competition files in a local cache (AG_DATA_CACHE), copied once per machine (flock), bound read-only into every session."""
    cache = E("AG_DATA_CACHE")
    if not cache:
        return task.public
    dst = os.path.join(cache, comp)
    os.makedirs(cache, exist_ok=True)
    with open(dst + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(dst + ".ok"):
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(task.public, dst)
            if not os.path.exists(os.path.join(dst, "description.md")):
                open(os.path.join(dst, "description.md"), "w").write(task.desc)
            open(dst + ".ok", "w").close()
    return dst


def is_done(path):
    try:
        for l in open(path):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if (
                isinstance(r, dict)
                and r.get("done")
                and r.get("ended") == "wall"
                and not r.get("crashed")
                and (r.get("wall_s") or 0) >= 0.98 * W
            ):
                return True
    except OSError:
        pass
    return False


def main(comp, arm, seed):
    import pandas as pd
    from mlebench.grade_helpers import InvalidSubmissionError

    assert arm in MAXJ, f"unknown agent {arm}; one of {list(MAXJ)}"
    miss = [k for k in REQ if k not in os.environ]
    assert not miss, f"required env not set: {miss}"
    assert CGROUP or E("AG_ALLOW_NO_CGROUP") == "1", (
        "AG_CGROUP_PARENT is required (AG_ALLOW_NO_CGROUP=1 only for tests)"
    )
    assert W > 0 and CT > 0 and RUNTIME in ("docker", "apptainer") and os.path.isdir(HF_CACHE), (
        "bad AG_WALL_S / AG_CMD_TIMEOUT / AG_RUNTIME / AG_HF_CACHE"
    )
    nrng = random.Random(f"{comp}/{NUDGE_KEY[arm]}/{seed}")
    task = Task(comp)
    short = task.short
    name = f"{short}_{arm}_s{seed}"
    maxj = MAXJ[arm]
    pb = PBUD.get(arm)
    free = arm != "reactive"
    rundir = os.path.join(E("AG_RUN_ROOT") or os.path.join(HERE, "runs"), RUN)
    os.makedirs(rundir, exist_ok=True)
    logp = os.path.join(rundir, name + ".jsonl")
    if is_done(logp):
        print(f"[{name}] already done, skipping", flush=True)
        return
    ctx_win = None if SCRIPT is not None else check_models()
    work = os.path.join(E("AG_WORK_ROOT") or os.path.join(rundir, "work"), RUN, name)
    tmpd = work + "_tmp"
    outd = os.path.join(rundir, "out", name)
    for d in (work, tmpd, outd):
        shutil.rmtree(d, ignore_errors=True)
    for d in ("submission", "working", "data", ".bin"):
        os.makedirs(os.path.join(work, d))
    os.makedirs(tmpd)
    os.makedirs(outd)
    data = node_data(task, comp)
    vp = os.path.join(work, ".bin", "validate")
    open(vp, "w").write(VALIDATE.replace("SAMPLE", task.sample))
    os.chmod(vp, 0o755)
    inner = dict(
        PATH="/home/.bin:/opt/conda/envs/agent/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS=THREADS,
        MKL_NUM_THREADS=THREADS,
        OPENBLAS_NUM_THREADS=THREADS,
        CUDA_VISIBLE_DEVICES="0",
        HF_HOME="/hf",
        TRANSFORMERS_CACHE="/hf/hub",
        TORCH_HOME="/hf/torch",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        XDG_CACHE_HOME="/tmp/.cache",
        HF_MODULES_CACHE="/tmp/hf_modules",
        MPLCONFIGDIR="/tmp/mpl",
    )
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        **{"APPTAINERENV_" + k: v for k, v in inner.items()},
    }  # nothing else of the host environment goes in
    box = [
        "apptainer",
        "--silent",
        "exec",
        "--nv",
        "--containall",
        "--home",
        f"{work}:/home",
        "--bind",
        f"{data}:/home/data:ro",
        "--bind",
        f"{tmpd}:/tmp",
        "--bind",
        f"{tmpd}:/var/tmp",
        "--bind",
        f"{HF_CACHE}:/hf:ro",
        "--pwd",
        "/home",
        E("AG_SIF", ""),
        "bash",
        "-c",
    ]

    def docker_argv(cname, cmd):
        """Same isolation with docker: no network; only the session dir, the read-only data and HF cache and a scratch /tmp are mounted; no host environment;
        own PID namespace (the container stops when the command returns); the session's one GPU by host index or MIG UUID."""
        a = [
            "docker",
            "run",
            "--rm",
            "--name",
            cname,
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cpus",
            str(THREADS),
            "--shm-size",
            "16g",
            "--pids-limit",
            "16384",
            "--security-opt",
            "no-new-privileges",
            "-v",
            f"{work}:/home",
            "-v",
            f"{data}:/home/data:ro",
            "-v",
            f"{tmpd}:/tmp",
            "-v",
            f"{HF_CACHE}:/hf:ro",
            "-w",
            "/home",
        ]
        if MEM_GB.isdigit():
            a += ["--memory", f"{MEM_GB}g"]
        if CGROUP:
            a += ["--cgroup-parent", CGROUP]
        if GPU_ID != "":
            a += ["--gpus", f"device={GPU_ID}"]
        for k, v in {**inner, "HOME": "/home", "USER": "agent", "LOGNAME": "agent"}.items():
            if k != "CUDA_VISIBLE_DEVICES" or GPU_ID != "":
                a += ["-e", f"{k}={v}"]  # inside the container the session's GPU is always device 0
        return a + ["--entrypoint", "bash", IMAGE, "-c", cmd]

    t_start = time.time()
    lock = threading.RLock()
    over = threading.Event()
    sig = [None]
    cprefix = f"ag_{RUN}_{name}_{os.getpid()}_"
    logf = open(logp, "w")
    trf = open(os.path.join(rundir, name + ".transcript.jsonl"), "w")

    def log(r):
        with lock:
            logf.write(json.dumps(r) + "\n")
            logf.flush()

    def now():
        return round(time.time() - t_start, 1)

    system = SYSTEM.format(
        th=THREADS,
        mem=MEM_GB,
        gpu=GPU_NAME,
        net=NET,
        ctx=CTX_MAX,
        mode=MODE[modekey(arm)].format(ct=CT / 60, h=OUT_HEAD, t=OUT_TAIL, fg=FG),
    )
    first = FIRST.format(desc=task.desc)
    messages = []

    def add(role, content):
        messages.append({"role": role, "content": content})
        trf.write(json.dumps({"role": role, "content": content}) + "\n")
        trf.flush()

    add("system", system)
    add("user", first)
    try:
        digest = (
            subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], capture_output=True, text=True, timeout=60
            ).stdout.strip()
            if RUNTIME == "docker"
            else None
        )
    except Exception:
        digest = None
    try:
        base = task.grade(pd.read_csv(os.path.join(task.public, task.sample)), task.answers)
    except Exception:
        base = None  # some sample submissions are not gradable
    log(
        {
            "meta": dict(
                comp=comp,
                short=short,
                arm=arm,
                seed=seed,
                maxjobs=maxj,
                P=pb,
                wall_s=W,
                cmd_timeout=CT,
                fg=FG,
                threads=THREADS,
                mem_gb=MEM_GB,
                gpu=GPU_NAME,
                gpu_id=GPU_ID,
                model=MODEL,
                base_url=BASE_URL,
                extra=EXTRA,
                ctx_max=CTX_MAX,
                reply_tok=REPLY_TOK,
                max_model_len=ctx_win,
                temperature=None,
                minimize=task.minimize,
                metric=task.metric,
                thresholds=task.thresholds,
                baseline_score=base,
                harness="proactive",
                runtime=RUNTIME,
                hf_cache=HF_CACHE,
                image=IMAGE if RUNTIME == "docker" else E("AG_SIF"),
                image_digest=digest,
                harness_sha1=hashlib.sha1(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                data=data,
                scripted=SCRIPT is not None,
            )
        }
    )
    log({"event": "prompt", "system": system, "first_user": first})

    # --- grading: a thread of its own; a symlink or a path outside the session dir is refused (it would be followed on the HOST)
    subdir = os.path.join(work, "submission")
    S = dict(sig=None)
    gl = threading.Lock()
    stop = threading.Event()

    def snapshot(final=False):
        if over.is_set() and not final:
            return
        with gl:
            ts = now()
            rec = dict(event="snap", t=min(ts, W) if final else ts, t_seen=ts, final=final)
            fd = dfd = None
            sc = None

            def put(status, msg, sig):
                if sig == S["sig"] and not final:
                    return
                S["sig"] = sig
                log({**rec, "score": sc, "status": status, "msg": msg})

            try:
                try:
                    dfd = os.open(subdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                    fd = os.open("submission.csv", os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=dfd)
                except FileNotFoundError:
                    if S["sig"] is not None or (final and not S.get("ab")):
                        S["sig"] = None
                        S["ab"] = True
                        log({**rec, "score": None, "status": "absent", "msg": "absent"})
                    return
                except OSError as e:
                    S["ab"] = False
                    return put("invalid", "invalid: not a regular file inside the session dir", ("os", e.errno))
                st = os.fstat(fd)
                S["ab"] = False
                if not stat.S_ISREG(st.st_mode):
                    return put("invalid", "invalid: not a regular file inside the session dir", ("nonreg", st.st_mode))
                rec["mtime"] = round(st.st_mtime - t_start, 1)
                if not final and ts > W:
                    return put("after_wall", "after the wall", ("late", ts))
                if st.st_size > MAX_CSV:
                    return put(
                        "invalid", "invalid: file larger than 200 MB", (st.st_mtime_ns, st.st_size, st.st_ino, None)
                    )
                os.set_blocking(fd, True)
                with os.fdopen(fd, "rb") as fh:
                    fd = None
                    data_ = fh.read(MAX_CSV + 1)
                sig = (st.st_mtime_ns, st.st_size, st.st_ino, hashlib.sha1(data_).hexdigest())
                if sig == S["sig"] and not final:
                    return
                try:
                    sc = task.grade(pd.read_csv(io.BytesIO(data_)), task.answers)
                    status, msg = "ok", "ok"
                except InvalidSubmissionError as e:
                    sc, status, msg = None, "invalid", f"invalid: {str(e)[:200]}"
                except Exception as e:
                    sc, status, msg = None, "invalid", f"invalid: error {repr(e)[:200]}"
                put(status, msg, sig)
            finally:
                for x in (fd, dfd):
                    if x is not None:
                        os.close(x)

    def snap_loop():
        while not stop.wait(SNAP_S):
            try:
                snapshot()
            except Exception as e:
                log({"event": "snap_error", "t": now(), "err": repr(e)[:200]})

    threading.Thread(target=snap_loop, daemon=True).start()

    def gpu_loop():
        q = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"] + (
            ["-i", GPU_ID] if GPU_ID else []
        )
        while not stop.wait(SNAP_S):
            try:
                v = [
                    float(x)
                    for x in subprocess.run(q, capture_output=True, text=True, timeout=15)
                    .stdout.strip()
                    .splitlines()[0]
                    .split(",")
                ]
            except Exception as e:
                log({"event": "gpu_error", "t": now(), "err": repr(e)[:200]})
                return
            log(
                {
                    "event": "gpu",
                    "t": now(),
                    "util": v[0],
                    "mem_mb": v[1],
                    "mem_total_mb": v[2],
                    "bg_jobs": sum(1 for j in list(jobs.values()) if j.get("bg") and not j["ev"].is_set()),
                }
            )

    threading.Thread(target=gpu_loop, daemon=True).start()

    def disk_loop():
        while not stop.wait(DISK_S):
            try:
                gb = (
                    sum(
                        int(
                            subprocess.run(
                                ["du", "-sk", d], capture_output=True, text=True, timeout=300
                            ).stdout.split()[0]
                        )
                        for d in (work, tmpd)
                    )
                    / 2**20
                )
                log({"event": "disk", "t": now(), "gb": round(gb, 3)})
                if gb > DISK_GB:
                    live = [j for j in list(jobs.values()) if not j["ev"].is_set()]
                    log({"event": "disk_cap", "t": now(), "gb": round(gb, 3), "killed": len(live)})
                    for j in live:
                        kill_job(j, "disk_cap")
            except Exception as e:
                log({"event": "disk_error", "t": now(), "err": repr(e)[:200]})

    threading.Thread(target=disk_loop, daemon=True).start()

    # --- jobs: every command is a process in its own container; a waiter thread stamps the real exit time
    jobs = {}
    nj = [0]
    mx = dict(all=0, bg=0)

    def waiter(j):
        j["p"].wait()
        j["tend"] = time.time()
        j["ev"].set()

    def start(cmd):
        with lock:
            if over.is_set():
                return None
            nj[0] += 1
            k = nj[0]
            try:
                outp = os.path.join(outd, f"job_{k:04d}.out")
                fo = open(outp, "w")
                cname = cprefix + str(k) if RUNTIME == "docker" else None
                p = subprocess.Popen(
                    docker_argv(cname, cmd) if cname else box + [cmd],
                    cwd=work,
                    env=env if not cname else {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": tmpd},
                    stdin=subprocess.DEVNULL,
                    stdout=fo,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception as e:
                log({"event": "job_error", "k": k, "t": now(), "err": repr(e)[:300], "cmd": cmd})
                return None
            j = dict(
                p=p,
                fo=fo,
                cname=cname,
                outp=outp,
                t0=now(),
                tabs=time.time(),
                tend=None,
                cmd=cmd,
                deadline=time.time() + CT,
                ev=threading.Event(),
                why=None,
                bg=False,
            )
            jobs[k] = j
            threading.Thread(target=waiter, args=(j,), daemon=True).start()
            mx["all"] = max(mx["all"], sum(not x["ev"].is_set() for x in jobs.values()))
            log({"event": "job_start", "k": k, "t": now(), "cmd": cmd})
        return k

    def kill_job(j, why):
        with lock:
            if j["ev"].is_set():
                return
            j["why"] = j["why"] or why
        if j["cname"]:
            subprocess.run(
                ["docker", "rm", "-f", j["cname"]], capture_output=True, timeout=60
            )  # killing the docker client does not stop the container
        try:
            os.killpg(j["p"].pid, signal.SIGKILL)  # apptainer: also ends the container's PID namespace
        except Exception:
            pass

    def kill_all(why):
        with lock:
            js = list(jobs.values())
        ts = [threading.Thread(target=lambda j=j: kill_job(j, why)) for j in js]
        for t in ts:
            t.start()
        for t in ts:
            t.join(90)

    def waitj(j, to=None):
        end = None if to is None else time.time() + to
        while not j["ev"].is_set() and not over.is_set() and (end is None or time.time() < end):
            j["ev"].wait(0.2)
        return j["ev"].is_set()

    def finish(k):
        with lock:
            j = jobs.pop(k)
        if not j["ev"].is_set():
            kill_job(j, "kill")
            j["ev"].wait(30)
        try:
            j["fo"].close()
            out = ht(j["outp"])
            rc = j["p"].returncode
            why = j["why"]
            log(
                {
                    "event": "job_end",
                    "k": k,
                    "t0": j["t0"],
                    "t1": round((j["tend"] or time.time()) - t_start, 1),
                    "exit": rc,
                    "why": why,
                    "bg": j["bg"],
                    "out_chars": os.path.getsize(j["outp"]),
                    "out": out,
                    "cmd": j["cmd"],
                }
            )
        except Exception as e:
            out, rc, why = "(output unreadable)", j["p"].returncode, j["why"]
            log({"event": "finish_error", "k": k, "t": now(), "err": repr(e)[:300]})
        status = {
            "timeout": "KILLED at the time limit",
            "kill": "killed by you",
            "output_cap": "KILLED: it wrote more than 64 MB of output (output limit exceeded)",
            "disk_cap": "KILLED: the session disk limit was exceeded",
        }.get(why, f"exit code {rc}")
        return (
            f"[job {k} finished, {status}]\n```\n{out or '(no output)'}\n```"
            if free
            else f"[command finished, {status}]\n```\n{out or '(no output)'}\n```"
        )

    def bgall():
        return [k for k, j in sorted(jobs.items()) if j["bg"]]

    def bgs():
        return [k for k, j in sorted(jobs.items()) if j["bg"] and not j["ev"].is_set()]

    def reap():
        return [finish(k) for k in [k for k in bgall() if jobs[k]["ev"].is_set()]]

    def running_lines():
        return [
            f"[running] job {k}: {j['cmd'].strip().splitlines()[0][:100]}"
            for k, j in sorted(jobs.items())
            if j["bg"] and not j["ev"].is_set()
        ]

    calls = []

    def ptokens():
        live = [j["tabs"] for j in jobs.values() if j["bg"] and not j["ev"].is_set()]
        return sum(n for t, n in calls if t >= min(live)) if live else 0

    ws = [None]
    tot = dict(waits=0, delivered=0, nominal=0, filled=0)

    def track():
        if not pb:
            return
        live = [j["tabs"] for j in jobs.values() if j["bg"] and not j["ev"].is_set()]
        if live and not ws[0]:
            ws[0] = dict(t0=now(), tabs=min(live), nudges=0)
        elif ws[0] and not live:
            sp = sum(n for t, n in calls if t >= ws[0]["tabs"])
            tot["waits"] += 1
            tot["delivered"] += sp
            tot["nominal"] += pb
            tot["filled"] += sp >= pb - 64
            log(
                {
                    "event": "wait",
                    "t": now(),
                    "P": pb,
                    "delivered": sp,
                    "job_s": round(now() - ws[0]["t0"], 1),
                    "nudges": ws[0]["nudges"],
                }
            )
            ws[0] = None

    def left():
        live = any(j["bg"] and not j["ev"].is_set() for j in jobs.values())
        return (pb - ptokens()) if pb and live else None

    def run_cmd(cmd):
        k = start(cmd)
        if k is None:
            return ["[The command could not be started.]"]
        j = jobs[k]
        if not free:
            waitj(j)
            return [] if over.is_set() else [finish(k)]
        if waitj(j, FG) or over.is_set():
            return [] if over.is_set() else [finish(k)]
        nb = len(bgs())
        lim = maxj
        if nb < lim:
            with lock:
                j["bg"] = True
                mx["bg"] = max(mx["bg"], nb + 1)
            log({"event": "bg", "k": k, "t": now(), "running": nb + 1})
            return [f"[job {k} started; still running after {FG} s]"]
        log({"event": "foreground", "k": k, "t": now(), "running": nb, "limit": lim, "why": "limit"})
        waitj(j)
        return [] if over.is_set() else [finish(k)]

    def watchdog():
        while not stop.wait(0.2):
            if time.time() >= t_start + W:
                sig[0] = sig[0] or "wall"
                wind_down("session_end")
                return
            for j in list(jobs.values()):
                if j["ev"].is_set():
                    continue
                if time.time() >= j["deadline"]:
                    kill_job(j, "timeout")
                elif os.path.getsize(j["outp"]) > MAX_OUT:
                    log({"event": "output_cap", "t": now(), "outp": j["outp"]})
                    kill_job(j, "output_cap")

    wl = threading.Lock()
    wound = [False]

    def wind_down(why):
        over.set()
        with wl:
            if wound[0]:
                return
            wound[0] = True
            try:
                kill_all(why)
            except Exception as e:
                log({"event": "kill_error", "t": now(), "err": repr(e)[:300]})
            th = threading.Thread(target=lambda: snapshot(True), daemon=True)
            th.start()
            th.join(60)
            if th.is_alive():
                log({"event": "final_snap_timeout", "t": now()})

    def on_sig(n, f):
        sig[0] = sig[0] or signal.Signals(n).name
        over.set()

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)
    threading.Thread(target=watchdog, daemon=True).start()

    def bg_call(fn, *a):
        box_ = {}
        ev = threading.Event()

        def run():
            try:
                box_["r"] = fn(*a)
            except BaseException as e:
                box_["e"] = e
            ev.set()

        threading.Thread(target=run, daemon=True).start()
        while not ev.wait(0.2):
            if over.is_set():
                raise Over()
        if "e" in box_:
            raise box_["e"]
        return box_["r"]

    def trim(why=None, ptok=None):
        n, ch = trim_messages(messages, first)
        trf.write(json.dumps({"role": "_trim", "dropped": n}) + "\n")
        trf.flush()
        tot = sum(len(m["content"]) for m in messages) + ch
        log(
            {
                "event": "trim",
                "t": now(),
                "dropped": n,
                "dropped_chars": ch,
                "dropped_tokens": round((ptok or tot // 3) * ch / tot),
                "why": why,
            }
        )

    i = 0
    spent = 0.0
    no_cmd = 0
    ended = None
    crashed = None
    terr = 0
    try:
        while not over.is_set():
            t0 = now()
            retries = 0
            while True:  # an endpoint outage must not end a long session
                try:
                    mt = REPLY_TOK if left() is None else max(1, min(REPLY_TOK, left()))
                    text, reasoning, u, lat = bg_call(chat, list(messages), i, mt)
                    break
                except Over:
                    raise
                except Exception as e:
                    retries += 1
                    body = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                    log({"event": "api_error", "t": now(), "err": repr(e)[:300], "body": body})
                    if getattr(e, "code", None) == 400 and len(messages) > 4:
                        trim("http 400")
                        continue  # a local server rejects a too-long prompt outright
                    if over.wait(30):
                        raise Over()
            if over.is_set():
                break  # the session ended during this call: its result is not used
            if text is None:
                ended = "script end"
                break
            spent += u.get("cost") or 0
            cmds = bash_blocks(text)
            cmd = cmds[0] if cmds else None
            from_reasoning = False
            if (
                not cmd
            ):  # some models (deepseek) put their one command at the end of the reasoning and leave the reply empty
                rb = bash_blocks(reasoning)
                if rb:
                    cmd = rb[0]
                    text = (text.strip() + "\n" if text.strip() else "") + f"```bash\n{cmd}\n```"
                    from_reasoning = True
            if pb and not u.get("completion_tokens"):
                u["completion_tokens"] = len((text or "") + (reasoning or "")) // 3
                log({"event": "usage_missing", "t": now(), "i": i, "est_tokens": u["completion_tokens"]})
            calls.append((time.time(), u.get("completion_tokens") or 0))
            log(
                {
                    "event": "llm",
                    "i": i,
                    "t0": t0,
                    "t1": now(),
                    "latency": lat,
                    "retries": retries,
                    "tokens": u.get("completion_tokens"),
                    "prompt_tokens": u.get("prompt_tokens"),
                    "cost": u.get("cost"),
                    "max_tokens": mt,
                    "finish_reason": u.get("_finish"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "n_blocks": len(cmds),
                    "text": text,
                    "reasoning": reasoning,
                    "from_reasoning": from_reasoning,
                    "running": len(bgs()),
                    "proactive_tokens": ptokens() if pb else None,
                }
            )
            track()
            add("assistant", text if cmd else "(reply without a ```bash block)")
            if (u.get("prompt_tokens") or sum(len(m["content"]) for m in messages) // 3) + (
                u.get("completion_tokens") or 0
            ) > CTX_MAX:
                trim(None, u.get("prompt_tokens"))
            i += 1
            parts = []
            b = BUILTIN.fullmatch(cmd.strip()) if (free and cmd) else None
            lf = left()
            nudge = lf is not None and lf >= 64 and (not cmd or re.fullmatch(r"wait(\s+\d+)?", cmd.strip()))
            try:
                if nudge:
                    ks = ", ".join(str(k) for k in bgs() if not jobs[k]["ev"].is_set())
                    parts = [nrng.choice(NUDGES).format(k=ks)]
                    ws[0]["nudges"] += 1 if ws[0] else 0
                    log({"event": "nudge", "t": now(), "spent": pb - lf, "P": pb, "empty": not cmd})
                elif not cmd:
                    no_cmd += 1
                    parts = ["[Nothing ran: your reply had no ```bash block.]"]
                elif b:
                    log(
                        {
                            "event": "builtin",
                            "i": i,
                            "t": now(),
                            "cmd": cmd.strip(),
                            "running": len(bgs()),
                            "proactive_tokens": ptokens(),
                        }
                    )
                    if b.group(1) == "wait":
                        if not bgall():
                            parts = ["[No job is running.]"]
                        while bgall() and not over.is_set() and not any(jobs[k]["ev"].is_set() for k in bgall()):
                            over.wait(0.2)
                    elif b.group(1) == "jobs":
                        if not bgall():
                            parts = ["[No jobs are running.]"]
                    elif b.group(2) or b.group(3):
                        k = int(b.group(2) or b.group(3))
                        if k not in jobs or not jobs[k]["bg"]:
                            parts = [f"[Job {k} is not running.]"]
                        elif b.group(3):
                            kill_job(jobs[k], "kill")
                            waitj(jobs[k], 30)
                            parts = [finish(k)]
                        else:
                            parts = [f"[job {k} output so far]\n```\n{ht(jobs[k]['outp']) or '(no output yet)'}\n```"]
                else:
                    parts = run_cmd(cmd)
            except Exception as e:
                terr += 1
                parts = ["[The command could not be run.]"]
                log({"event": "turn_error", "t": now(), "err": repr(e)[:300]})
                if terr > 20:
                    raise
            if over.is_set():
                break
            track()
            lf = left()
            if (
                lf is not None and lf < 64
            ):  # the proactive budget is spent: hold the next model call until every background job has ended
                pt = ptokens()
                th = now()
                log({"event": "budget_hit", "t": th, "proactive_tokens": pt, "P": pb, "running": len(bgs())})
                while any(not jobs[k]["ev"].is_set() for k in bgs()) and not over.is_set():
                    over.wait(0.2)
                log({"event": "hold_end", "t": now(), "held_s": round(now() - th, 1), "proactive_tokens": pt})
                track()
                if over.is_set():
                    break
            if free:
                parts = reap() + parts + running_lines()
            add("user", "\n\n".join(parts) or "[No output.]")
    except Over:
        pass
    except Exception as e:
        crashed = repr(e)[:300]
        print(f"[{name}] crashed: {crashed}", flush=True)
    ended = ended or (
        "signal " + sig[0] if sig[0] and sig[0] != "wall" else "wall" if over.is_set() or now() >= W else None
    )

    def sweep():
        for _ in range(30):
            ids = subprocess.run(
                ["docker", "ps", "-aq", "--filter", "name=^" + re.escape(cprefix)],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout.split()
            if not ids:
                return
            subprocess.run(["docker", "rm", "-f"] + ids, capture_output=True, timeout=120)
            time.sleep(0.5)
        log({"event": "sweep_incomplete", "t": now()})

    for step in (
        lambda: wind_down("signal" if sig[0] and sig[0] != "wall" else "session_end"),
        lambda: [finish(k) for k in list(jobs)],
        track,
        stop.set,
        sweep if RUNTIME == "docker" else (lambda: None),
    ):
        try:
            step()
        except Exception as e:
            log({"event": "teardown_error", "t": now(), "err": repr(e)[:300]})
    ok = not crashed and (ended == "script end" or (ended == "wall" and now() >= 0.98 * W))
    log(
        {
            ("done" if ok else "aborted"): True,
            "wall_s": now(),
            "turns": i,
            "no_cmd": no_cmd,
            "jobs": nj[0],
            "max_concurrent_jobs": mx["all"],
            "max_bg_jobs": mx["bg"],
            "waits": tot["waits"],
            "wait_delivered_sum": tot["delivered"],
            "wait_nominal_sum": tot["nominal"],
            "waits_filled": tot["filled"],
            "ended": ended,
            "crashed": crashed,
            "spent_usd": round(spent, 4),
        }
    )


def _selftest():
    assert bash_blocks("x\n```bash\ncat > a.py <<'EOF'\ns = '```'\nEOF\npython a.py\n```\ntail")[0].endswith(
        "python a.py"
    )
    assert (
        bash_blocks("```bash\nwait\n```") == ["wait"]
        and bash_blocks("no block") == []
        and bash_blocks("```bash\nunclosed") == []
    )
    assert (
        BUILTIN.fullmatch("wait")
        and BUILTIN.fullmatch("kill 3").group(3) == "3"
        and BUILTIN.fullmatch("out 12").group(2) == "12"
    )
    assert (
        not BUILTIN.fullmatch("wait; rm -rf x")
        and not BUILTIN.fullmatch("kill -9 3")
        and not BUILTIN.fullmatch("python a.py")
    )
    m = [{"role": "system", "content": "s"}, {"role": "user", "content": "f"}]
    for _ in range(20):
        m += [{"role": "assistant", "content": "a" * 100}, {"role": "user", "content": "u" * 100}]
    k, ch = trim_messages(m, "f")
    assert 18 <= k <= 24 and ch == k * 100 and m[2]["role"] == "assistant" and m[1]["content"].startswith("f")
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".out") as f:
        f.write("a" * 50000 + "END")
        f.flush()
        r = ht(f.name)
        assert (
            r.startswith("a" * OUT_HEAD)
            and r.endswith("a" * (OUT_TAIL - 3) + "END")
            and len(r) < OUT_HEAD + OUT_TAIL + 60
            and "46003 bytes omitted" in r
        )
    texts = {}
    for a in MAXJ:
        s = SYSTEM.format(th=1, mem=1, gpu="g", net=NET, ctx=1, mode=MODE[modekey(a)].format(ct=9, h=1, t=1, fg=30))
        assert "{" not in s and not re.search(
            r"remain|minute|\bmin\b|session lasts", re.sub(r"at most [\d.]+ min", "", s)
        )
        texts[a] = s
    assert (
        texts["proactive_uncapped"] == texts["proactive_1k"] == texts["proactive_16k"]
        and "At most 1 job" in texts["proactive_uncapped"]
        and "pip does not work" in texts["reactive"]
    )
    assert set(NUDGE_KEY) == set(MAXJ)
    print("selftest ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest()
        sys.exit(0)
    if len(sys.argv) != 4:
        sys.exit("usage: online/agent.py TASK AGENT SEED   (or --selftest)")
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
