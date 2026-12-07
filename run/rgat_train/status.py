"""Report progress of a detached RGAT training suite without loading torch."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return {}


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="Suite path or name; default latest suite")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.suite is None:
        candidates = sorted((HERE / "runs").glob("*/suite.json"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            parser.error("No RGAT suite found")
        suite = candidates[-1].parent
    else:
        suite = args.suite.resolve() if args.suite.is_dir() else HERE / "runs" / args.suite
    manifest = read_json(suite / "suite.json")
    if not manifest:
        parser.error(f"Missing suite.json: {suite}")
    results = []
    for record in manifest["tasks"]:
        output = Path(record["output"])
        status, pid, exit_record = (read_json(output / name) for name in ("status.json", "pid.json", "exit_code.json"))
        training_pid = pid.get("training_pid")
        process_alive = alive(training_pid)
        stop_record = read_json(output / "stop_record.json")
        if stop_record.get("requested_by") == "user" and exit_record.get("exit_code") == -15:
            state = "stopped_by_user"
        elif exit_record:
            state = "completed" if exit_record.get("exit_code") == 0 else "failed"
        elif training_pid and not process_alive:
            # A sandbox may hide tmux's host processes. A missing PID alone
            # cannot establish that training stopped; retain the last stage.
            state = status.get("stage", "unknown") + " (PID unverified)"
        else:
            state = status.get("stage", "starting" if training_pid else "pending")
        results.append(dict(task=record["task"], state=state, pid=training_pid, process_alive=process_alive,
                            epoch=status.get("epoch"), step=status.get("step"),
                            train_samples=status.get("train_samples"),
                            best_epoch=status.get("best_epoch"), best_score=status.get("best_score", status.get("best_valid_score")),
                            bad_epochs=status.get("early_stop_bad_epochs", status.get("bad_epochs")),
                            early_stopped=status.get("early_stopped", False),
                            exit_code=exit_record.get("exit_code"), status=status,
                            log=record["log"], output=str(output)))
    payload = dict(session=manifest["session"], suite=str(suite), launch_stage=manifest["stage"], tasks=results)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(f"Session: {payload['session']}  |  {suite}")
    print(f"{'task':14} {'state':28} {'pid':9} {'epoch':7} {'step':8} {'samples':9} {'best@':7} {'score':9} {'bad':5} {'early':6} exit")
    for row in results:
        print(f"{row['task']:14} {row['state']:28} {str(row['pid'] or '-'):9} "
              f"{str(row['epoch'] if row['epoch'] is not None else '-'):7} "
              f"{str(row['step'] if row['step'] is not None else '-'):8} "
              f"{str(row['train_samples'] if row['train_samples'] is not None else '-'):9} "
              f"{str(row['best_epoch'] if row['best_epoch'] is not None else '-'):7} "
              f"{format(row['best_score'], '.5f') if isinstance(row['best_score'], (int, float)) else '-':9} "
              f"{str(row['bad_epochs'] if row['bad_epochs'] is not None else '-'):5} "
              f"{str(row['early_stopped']):6} "
              f"{row['exit_code'] if row['exit_code'] is not None else '-'}")
    print("Each task's progress, train.log and checkpoints are stored in its output directory.")
    if any(row["pid"] and not row["process_alive"] and row["exit_code"] is None for row in results):
        print("PID unverified: the process is absent or hidden by the current environment; "
              "the displayed stage is the last recorded progress, not proof of a live process.")


if __name__ == "__main__":
    main()
