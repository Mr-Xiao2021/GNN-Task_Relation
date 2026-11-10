"""Run the real-shape preflight and full Cora experiment inside one tmux job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gnn-quantization", choices=("nodewise", "mega_degree"), default="nodewise")
    parser.add_argument("--resume-run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume_run)
    os.chdir(ROOT)
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                       TOKENIZERS_PARALLELISM="false", TRITON_CACHE_DIR=str(output / "triton_cache"))
    sources = sorted((ROOT / "run/our_qat").glob("*.py"))
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    provenance = output / "sources.json"
    if args.resume_run:
        saved = json.loads(provenance.read_text())
        if saved["sha256"] != hashes:
            raise RuntimeError("Source files changed since launch; review before resuming this run")
        if saved.get("gnn_quantization", "nodewise") != args.gnn_quantization:
            raise RuntimeError("GNN quantization mode changed since launch")
    else:
        snapshot = output / "source"
        snapshot.mkdir()
        for path in sources:
            shutil.copy2(path, snapshot / path.name)
        write_json(provenance, dict(sha256=hashes, created_at=now(), gnn_quantization=args.gnn_quantization,
                                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    common = [sys.executable, "-B", "-u", "run/our_qat/experiment.py", "--device", "cuda:0",
              "--precision-layout", "nodewise", "--scope", "joint", "--allocation", "learned",
              "--gnn-quantization", args.gnn_quantization,
              "--candidate-bits", "2", "4", "8", "--max-length", "500", "--hop", "2",
              "--max-nodes-per-hop", "100", "--num-layers", "6", "--emb-dim", "768",
              "--batch-size", "8", "--text-batch-size", "8", "--eval-batch-size", "16",
              "--transformer-lr", "1e-6", "--gnn-lr", "1e-5", "--policy-lr", "1e-3",
              "--clip-lr", "1e-4", "--target-ratio", "0.08", "--budget-weight", "5",
              "--freeze-bn", "--seed", "1", "--threads", "4"]
    preflight = common + ["--output", str(output / "preflight"), "--epochs", "2", "--warmup-epochs", "1",
                          "--budget-ramp-epochs", "1", "--val-interval", "1", "--train-limit", "8", "--eval-limit", "16"]
    training = common + ["--output", str(output / "train"), "--epochs", "200", "--warmup-epochs", "5",
                         "--budget-ramp-epochs", "20", "--val-interval", "5", "--train-limit", "0", "--eval-limit", "0"]
    write_json(output / "commands.json", dict(preflight=preflight, training=training, gpu=args.gpu,
                                             gnn_quantization=args.gnn_quantization))

    def run(phase, command):
        write_json(output / "runner.json", dict(status="running", phase=phase, started_at=now(), pid=os.getpid()))
        print(f"{now()} {phase} started", flush=True)
        with (output / f"{phase}.log").open("a" if args.resume_run else "w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            write_json(output / "runner.json", dict(status="running", phase=phase, updated_at=now(),
                                                     pid=os.getpid(), child_pid=process.pid))
            code = process.wait()
        if code:
            write_json(output / "runner.json", dict(status="failed", phase=phase, exit_code=code, updated_at=now()))
            raise SystemExit(code)
        print(f"{now()} {phase} finished", flush=True)

    if not args.resume_run:
        run("preflight", preflight)
        metrics = json.loads((output / "preflight/metrics.json").read_text())
        if metrics["completed_epochs"] != 2:
            raise RuntimeError("Preflight did not complete both warmup and learned precision updates")
    else:
        last = output / "train/last.pt"
        if not last.is_file():
            raise RuntimeError("Resume requires train/last.pt")
        training += ["--resume", str(last)]
    run("train", training)
    write_json(output / "runner.json", dict(status="complete", phase="done", completed_at=now(), epochs=200))


if __name__ == "__main__":
    main()
