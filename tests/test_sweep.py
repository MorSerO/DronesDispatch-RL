"""Seed/run-dir overrides, effective-config record and the multi-seed sweep helpers."""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

from dronesim import cli
from dronesim.training.config import load_training_config

_SWEEP_PATH = Path(__file__).resolve().parents[1] / "examples" / "run_sweep.py"
_spec = importlib.util.spec_from_file_location("run_sweep", _SWEEP_PATH)
run_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_sweep)


def test_train_cli_overrides_seed_and_run_dir(monkeypatch, tmp_path):
    captured = {}

    class FakeTrainer:
        def __init__(self, config):
            captured["config"] = config

        def request_stop(self):
            pass

        def train(self, max_updates=None):
            captured["trained"] = True

    monkeypatch.setattr("dronesim.training.trainer.PPOTrainer", FakeTrainer)
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv",
        ["dronesim-train", "--size", "small", "--seed", "7", "--run-dir", str(run_dir)],
    )
    cli.train_main()
    assert captured["trained"]
    assert captured["config"].seed == 7
    assert Path(captured["config"].run_dir) == run_dir


def test_trainer_writes_effective_config(tmp_path):
    from dataclasses import replace

    from dronesim.training.trainer import PPOTrainer

    base = load_training_config("configs/train_small.yaml")
    config = replace(
        base, device="cpu", num_envs=2, seed=123, run_dir=str(tmp_path / "run"),
        ppo=replace(base.ppo, rollout_steps=64, total_env_steps=128, mixed_precision=False),
    )
    trainer = PPOTrainer(config)
    trainer.writer.close()
    trainer.env.close()
    saved = json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 123
    assert saved["ppo"]["total_env_steps"] == 128


def test_small_presets_share_the_updated_curriculum():
    names = ["train_small"] + [
        path.stem for path in Path("configs").glob("ablation_*.yaml")
    ]
    reference = load_training_config("configs/train_small.yaml")
    assert reference.ppo.total_env_steps == 40_000_000
    stages = {stage.name: stage for stage in reference.curriculum}
    assert stages["C0_wait_liftoff"].max_env_steps == 0
    assert stages["C1_single_open"].max_env_steps == 6_000_000
    assert stages["C2_pair_sparse"].success_threshold == 0.90
    assert stages["C2_pair_sparse"].max_env_steps == 10_000_000
    for name in names:
        config = load_training_config(f"configs/{name}.yaml")
        assert config.curriculum == reference.curriculum, name
        assert config.ppo.total_env_steps == reference.ppo.total_env_steps, name


def test_reached_steps_tolerates_truncated_lines(tmp_path):
    assert run_sweep.reached_steps(tmp_path) == 0
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps({"global_steps": 100}) + "\n"
        + json.dumps({"global_steps": 300}) + "\n"
        + '{"global_steps": 4',
        encoding="utf-8",
    )
    assert run_sweep.reached_steps(tmp_path) == 300


def test_newest_checkpoint_prefers_latest_write(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    assert run_sweep.newest_checkpoint(tmp_path) is None
    checkpoints.mkdir()
    final = checkpoints / "final.pt"
    step = checkpoints / "step-5000.pt"
    final.write_bytes(b"x")
    step.write_bytes(b"x")
    now = time.time()
    os.utime(final, (now - 100, now - 100))
    os.utime(step, (now, now))
    assert run_sweep.newest_checkpoint(tmp_path) == step
    os.utime(final, (now + 100, now + 100))
    assert run_sweep.newest_checkpoint(tmp_path) == final


def test_sweep_dry_run_plans_resume_and_skip(monkeypatch, tmp_path, capsys):
    root = tmp_path / "sweeps"
    finished = root / "train_small" / "seed-1"
    finished.mkdir(parents=True)
    (finished / "metrics.jsonl").write_text(
        json.dumps({"global_steps": 40_000_000}) + "\n", encoding="utf-8"
    )
    partial = root / "train_small" / "seed-2"
    (partial / "checkpoints").mkdir(parents=True)
    (partial / "metrics.jsonl").write_text(
        json.dumps({"global_steps": 1000}) + "\n", encoding="utf-8"
    )
    (partial / "checkpoints" / "final.pt").write_bytes(b"x")
    monkeypatch.setattr(
        sys, "argv",
        [
            "run_sweep.py", "--configs", "configs/train_small.yaml", "--seeds", "1", "2", "3",
            "--root", str(root), "--device", "cpu", "--dry-run",
        ],
    )
    run_sweep.main()
    out = capsys.readouterr().out
    assert "skip" in out and "seed-1" in out
    assert "resume from" in out and "final.pt" in out
    assert "start:" in out and "seed-3" in out
    assert "--seed 3" in out and "--device cpu" in out


@pytest.mark.parametrize("budget", [None, 2048])
def test_build_command_passes_overrides(budget):
    import argparse

    args = argparse.Namespace(device="cuda:0", num_envs=None, total_steps=budget)
    command = run_sweep.build_command(
        Path("configs/train_small.yaml"), 5, Path("runs/x"), args, Path("ck.pt")
    )
    assert command[0] == sys.executable
    assert command[command.index("--seed") + 1] == "5"
    assert command[command.index("--resume") + 1] == "ck.pt"
    assert ("--total-steps" in command) == (budget is not None)
