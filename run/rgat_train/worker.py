"""Supervise one detached training process and record its PID/exit status.

This wrapper intentionally remains alive until the trainer exits so failures
cannot disappear with a closed tmux window. It does not restart failed jobs.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("A trainer command must follow --")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = now()
    child = None
    with (output / "train.log").open("a", buffering=1) as log:
        log.write(f"[{started}] RGAT worker starting: {json.dumps(command)}\n")
        try:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            atomic_json(output / "pid.json", dict(worker_pid=os.getpid(), training_pid=child.pid,
                                                  started_at=started, command=command,
                                                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")))
            print(f"Training PID {child.pid}; live log: {output / 'train.log'}", flush=True)

            def forward(signum, _frame):
                if child.poll() is None:
                    # Only signal this worker's own trainer process group.
                    os.killpg(child.pid, signal.SIGTERM if signum == signal.SIGHUP else signum)

            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(signum, forward)
            returncode = child.wait()
            record = dict(exit_code=returncode, started_at=started, finished_at=now(),
                          training_pid=child.pid, succeeded=returncode == 0)
        except BaseException as error:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()
            record = dict(exit_code=1, started_at=started, finished_at=now(),
                          succeeded=False, error=repr(error))
            returncode = 1
        atomic_json(output / "exit_code.json", record)
        log.write(f"[{now()}] RGAT worker finished: {json.dumps(record)}\n")
        print(f"Trainer exited with code {returncode}; details: {output / 'exit_code.json'}", flush=True)
    raise SystemExit(returncode if returncode >= 0 else 128 - returncode)


if __name__ == "__main__":
    main()
