"""Run every (config, seed) training pair one after another, resuming interrupted runs.

Each pair trains in ``<root>/<config stem>/seed-<seed>``. A pair whose ``metrics.jsonl``
already reached the configured step budget is skipped. An interrupted pair resumes from
its newest checkpoint (``final.pt`` or ``step-*.pt``, by modification time). Ctrl+C stops
the current run cleanly (the trainer saves ``final.pt``) and ends the sweep.

A directory whose recorded ``config.json`` describes a different experiment stops the sweep
before anything is trained. A pair whose student never passed its teacher's check
(``teacher_failed.json``) is reported and skipped.

Example:
    python examples/run_sweep.py --configs configs/train_small.yaml \
        configs/ablation_small_ippo.yaml --seeds 42 43 44 --device cuda:0
    python examples/run_sweep.py --configs configs/train_small.yaml --seeds 42 --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from dronesim.training.config import TrainingConfig, config_differences, load_training_config

TRAIN_ENTRY = "import sys; from dronesim.cli import train_main; sys.exit(train_main())"


def reached_steps(run_dir: Path) -> int:
    """Largest ``global_steps`` logged in ``metrics.jsonl`` (0 when missing or empty)."""
    metrics = run_dir / "metrics.jsonl"
    if not metrics.exists():
        return 0
    steps = 0
    with metrics.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                steps = max(steps, int(json.loads(line).get("global_steps", 0)))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue  # tolerate a line cut off by a hard stop
    return steps


def newest_checkpoint(run_dir: Path) -> Path | None:
    checkpoint_dir = run_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return None
    candidates = [checkpoint_dir / "final.pt", *checkpoint_dir.glob("step-*.pt")]
    existing = [path for path in candidates if path.exists()]
    return max(existing, key=lambda path: path.stat().st_mtime) if existing else None


def effective_config(config: Path, seed: int, args: argparse.Namespace) -> TrainingConfig:
    """The configuration the trainer will run with, including this sweep's overrides."""
    loaded = replace(load_training_config(config), seed=seed)
    return loaded if args.num_envs is None else replace(loaded, num_envs=args.num_envs)


def conflicting_settings(run_dir: Path, config: TrainingConfig) -> list[str]:
    """Differences from the experiment already recorded in `run_dir` (empty when none)."""
    record = run_dir / "config.json"
    if not record.exists():
        return []
    return config_differences(json.loads(record.read_text(encoding="utf-8")), config)


def build_command(
    config: Path, seed: int, run_dir: Path, args: argparse.Namespace, resume: Path | None
) -> list[str]:
    command = [
        sys.executable, "-c", TRAIN_ENTRY,
        "--config", str(config), "--seed", str(seed), "--run-dir", str(run_dir),
    ]
    if args.device:
        command += ["--device", args.device]
    if args.num_envs is not None:
        command += ["--num-envs", str(args.num_envs)]
    if args.total_steps is not None:
        command += ["--total-steps", str(args.total_steps)]
    if resume is not None:
        command += ["--resume", str(resume)]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential multi-config, multi-seed training")
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--root", type=Path, default=Path("artifacts/sweeps"))
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--total-steps", type=int, help="override every config's step budget")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without training")
    args = parser.parse_args()

    blocked = False
    for config in args.configs:
        for seed in args.seeds:
            run_dir = args.root / config.stem / f"seed-{seed}"
            differences = conflicting_settings(run_dir, effective_config(config, seed, args))
            if differences:
                blocked = True
                print(f"{run_dir} holds a different experiment:\n  " + "\n  ".join(differences))
    if blocked:
        print("nothing was trained; use another --root or move the old directory away")
        sys.exit(2)

    for config in args.configs:
        budget = args.total_steps or load_training_config(config).ppo.total_env_steps
        for seed in args.seeds:
            run_dir = args.root / config.stem / f"seed-{seed}"
            done = reached_steps(run_dir)
            if done >= budget:
                print(f"skip {run_dir}: {done:,}/{budget:,} steps already trained", flush=True)
                continue
            failure = run_dir / "teacher_failed.json"
            if failure.exists():
                print(f"skip {run_dir}: student never passed, see {failure}", flush=True)
                continue
            resume = newest_checkpoint(run_dir) if done else None
            command = build_command(config, seed, run_dir, args, resume)
            action = f"resume from {resume}" if resume else "start"
            print(f"{action}: {run_dir} ({done:,}/{budget:,} steps)", flush=True)
            if args.dry_run:
                print("  " + " ".join(command[3:]), flush=True)
                continue
            # Popen instead of run(): run() kills the child on Ctrl+C, which would interrupt
            # the trainer while it writes final.pt. The child receives the same Ctrl+C.
            process = subprocess.Popen(command)
            interrupted = False
            while True:
                try:
                    returncode = process.wait()
                    break
                except KeyboardInterrupt:
                    interrupted = True
                    print("waiting for the trainer to save final.pt ...", flush=True)
            if interrupted:
                print("sweep interrupted; rerun the same command to resume", flush=True)
                return
            if returncode != 0:
                print(f"run failed with exit code {returncode}: {run_dir}", flush=True)
                sys.exit(returncode)
            if failure.exists():
                print(f"student never passed the teacher check: {run_dir}", flush=True)
                continue
            if reached_steps(run_dir) < budget:
                print("run stopped before its budget; rerun the same command to resume")
                return


if __name__ == "__main__":
    main()
