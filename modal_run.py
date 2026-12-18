"""Run any training script of relevance/ or sentiment/ on a Modal GPU (H200, falls back to H100).
Training only: inference stays local on CPU (design constraint: CPU-only inference).

Volume `headlines-vol` layout:  /relevance/{*.py,data,oof,ckpt,logs}  /sentiment/...  /hf_cache  /runs.log

First time (or after data / oof change locally) - upload data + code + oof of both projects (.venv, ckpt are skipped):
  modal run modal_run.py::upload

Run a script (the project's top-level code files are re-synced first, so local code edits are always used):
  modal run modal_run.py::main --script relevance/02_transformer.py --args="--model xlm-roberta-base --tag smoke --epochs 0.05"
  modal run modal_run.py::main --script sentiment/05_joint.py --args="..."
  (write --args="..." with "=", so the inner --flags are not parsed by modal)
  Add `--detach` after `run` (e.g. modal run --detach modal_run.py::main ...) to keep the job running if the local terminal closes.

Download results:
  modal volume get --force headlines-vol /relevance/oof relevance
  modal volume get --force headlines-vol /relevance/logs relevance
  modal volume get --force headlines-vol /relevance/ckpt/<tag> relevance/ckpt
  modal volume get --force headlines-vol /runs.log .

Every run writes /<project>/logs/<tag>_<time>.log (full output + minutes + approx $) and appends a line to /runs.log.
"""
import os, sys, time, shlex, pathlib, datetime, subprocess
import modal

ROOT = pathlib.Path(__file__).resolve().parent
PROJECTS = ("relevance", "sentiment")
SKIP_DIRS = {".venv", "ckpt", "__pycache__", ".ipynb_checkpoints", ".vscode", "subs", "logs"}
UPLOAD_DIRS = ("data", "oof")
CODE_EXT = {".py", ".txt", ".md"}

GPUS = ["H200", "H100"]          # first available wins
CPU, MEM_MB = 8.0, 16384
TIMEOUT_S = 3 * 3600
# Approximate Modal list prices in $/s (modal.com/pricing, Dec 2026); check the page, they change.
GPU_RATE = {"H200": 0.001386, "H100": 0.001192}
CPU_RATE, MEM_RATE = 0.0000131, 0.00000222   # per physical core / per GiB, $/s

vol = modal.Volume.from_name("headlines-vol", create_if_missing=True)


def _requirements():
    reqs = set()
    for p in PROJECTS:
        f = ROOT / p / "requirements.txt"
        if f.exists():
            reqs |= {l.strip() for l in f.read_text().splitlines()
                     if l.strip() and not l.startswith("#") and not l.strip().lower().startswith("torch")}
    return sorted(reqs)


image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")   # CUDA build
         .pip_install(*_requirements())
         .env({"HF_HOME": "/vol/hf_cache", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}))

app = modal.App("headlines", image=image)


def _gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "?", "none"
    kind = next((g for g in GPU_RATE if g in out.upper()), "?")
    return kind, out


@app.function(gpu=GPUS, cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_S, volumes={"/vol": vol},
              secrets=[modal.Secret.from_name("huggingface")])   # HF_TOKEN for gated models (e.g. allmalab/bert-large-aze)
def train(script: str, args: str = "") -> dict:
    proj, rel = script.replace("\\", "/").split("/", 1)
    cwd = f"/vol/{proj}"
    argv = shlex.split(args)
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else pathlib.Path(rel).stem
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    os.makedirs(f"{cwd}/logs", exist_ok=True)
    log_path = f"{cwd}/logs/{tag}_{stamp}.log"
    kind, gpu_full = _gpu_name()
    cmd = [sys.executable, "-u", rel] + argv
    header = f"[modal] {stamp} UTC | GPU {gpu_full} | cwd {cwd} | cmd {' '.join(shlex.quote(c) for c in cmd)}"
    print(header, flush=True)

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(header + "\n")
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True); log.write(line); log.flush()
        code = p.wait()
        secs = time.time() - t0
        cost = secs * (GPU_RATE.get(kind, max(GPU_RATE.values())) + CPU * CPU_RATE + MEM_MB / 1024 * MEM_RATE)
        summary = (f"[modal] exit {code} | {secs/60:.1f} min | ~${cost:.2f} "
                   f"({kind} + {CPU:g} CPU + {MEM_MB//1024} GiB, approx list price; excludes cold start/image build)")
        log.write(summary + "\n")
    print(summary, flush=True)
    # Parallel runs all append to /vol/runs.log: persist this run's files, then reload so the append goes onto
    # the latest committed runs.log (otherwise the last container to commit drops the other runs' lines).
    vol.commit()
    try:
        vol.reload()
    except Exception as e:
        print(f"[modal] volume reload failed ({e}); runs.log may miss lines of parallel runs", flush=True)
    with open("/vol/runs.log", "a", encoding="utf-8") as f:
        f.write(f"{stamp}\t{script}\t{args}\t{kind}\texit={code}\t{secs/60:.1f} min\t~${cost:.2f}\t{log_path[4:]}\n")
    vol.commit()
    return {"exit": code, "minutes": round(secs / 60, 1), "usd": round(cost, 2), "gpu": gpu_full, "log": log_path[4:]}


def _iter_files(proj: str, full: bool):
    base = ROOT / proj
    for f in base.iterdir():
        if f.is_file() and f.suffix in CODE_EXT:
            yield f, f"/{proj}/{f.name}"
    if full:
        for d in UPLOAD_DIRS:
            for f in (base / d).rglob("*"):
                if f.is_file() and not (set(f.relative_to(base).parts) & SKIP_DIRS):
                    yield f, f"/{proj}/{f.relative_to(base).as_posix()}"


def _upload(full: bool):
    n = size = 0
    with vol.batch_upload(force=True) as batch:
        for proj in PROJECTS:
            for local, remote in _iter_files(proj, full):
                batch.put_file(str(local), remote); n += 1; size += local.stat().st_size
    print(f"[upload] {'data+oof+code' if full else 'code'}: {n} files, {size/1e6:.1f} MB -> headlines-vol")


@app.local_entrypoint()
def upload():
    """Upload code + data + oof of relevance/ and sentiment/ (no .venv, ckpt)."""
    _upload(full=True)


@app.local_entrypoint()
def main(script: str, args: str = ""):
    """Sync code, then run `script` (e.g. relevance/02_transformer.py) with `args` on the GPU."""
    proj = script.replace("\\", "/").split("/", 1)[0]
    assert proj in PROJECTS and (ROOT / script).exists(), f"script not found: {script}"
    _upload(full=False)
    res = train.remote(script, args)
    print(f"[done] {res}")
    if res["exit"] != 0:
        raise SystemExit(res["exit"])
