"""End-to-end rollout, PPO update, curriculum, logging, and checkpoint loop."""

from __future__ import annotations

import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dronesim.sim.baseline import RuleBasedController
from dronesim.training.buffer import RolloutBuffer, TeacherBuffer
from dronesim.training.config import (
    TrainingConfig,
    automatic_minibatch_size,
)
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer, PPOUpdateMetrics


class PPOTrainer:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.device = _resolve_device(config.device)
        _seed_everything(config.seed)
        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.run_dir / "tensorboard")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.model = CloudBrainActorCritic(config.model).to(self.device)
        self.ppo = PPOOptimizer(self.model, config.ppo, self.device)
        self.teacher = RuleBasedController()
        self.global_steps = 0
        self.update_index = 0
        self.stage_index = 0
        self.stage_steps = 0
        self.promotion_qualification_steps = 0
        self.map_refresh_index = 0
        self.stop_requested = False
        self.last_checkpoint_steps = 0
        self.recent_success: deque[float] = deque(maxlen=200)
        self.recent_collision: deque[float] = deque(maxlen=200)
        self.recent_lateness: deque[float] = deque(maxlen=200)
        self.env = self._build_stage_env()
        self.observation, _ = self.env.reset(self._stage_seed())
        self.minibatch_size = self._resolve_minibatch_size()
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None

    def train(self, max_updates: int | None = None, save_final_checkpoint: bool = True) -> None:
        started = time.perf_counter()
        print(
            f"model_parameters={self.model.parameter_count:,} device={self.device} "
            f"num_envs={self.config.num_envs} rollout={self.config.ppo.rollout_steps} "
            f"batch_steps={self.config.ppo.rollout_steps * self.config.num_envs} "
            f"minibatch={self.minibatch_size} amp={self.ppo.amp_enabled} "
            f"amp_dtype={self.config.ppo.amp_dtype}"
        )
        while self.global_steps < self.config.ppo.total_env_steps and not self.stop_requested:
            if max_updates is not None and self.update_index >= max_updates:
                break
            teacher_mode = self._using_teacher()
            rollout_started = time.perf_counter()
            if teacher_mode:
                self._collect_teacher_rollout()
            else:
                self._collect_rollout()
            rollout_seconds = time.perf_counter() - rollout_started
            update_started = time.perf_counter()
            if teacher_mode:
                assert self.teacher_buffer is not None
                teacher_loss = self.ppo.imitate(
                    self.teacher_buffer,
                    self.minibatch_size,
                    self.config.curriculum[self.stage_index].teacher_update_epochs,
                )
                update_metrics = None
            else:
                update_metrics = self.ppo.update(self.buffer, self.minibatch_size)
                teacher_loss = None
            update_seconds = time.perf_counter() - update_started
            batch_steps = self.config.ppo.rollout_steps * self.config.num_envs
            self.global_steps += batch_steps
            self.stage_steps += batch_steps
            self.update_index += 1
            learning_rate = self.ppo.set_progress(self.global_steps)
            promotion_reason = None if teacher_mode else self._assess_curriculum(batch_steps)
            self._log_update(
                update_metrics,
                rollout_seconds,
                update_seconds,
                learning_rate,
                started,
                teacher_loss=teacher_loss,
            )
            self.buffer.clear()
            if self.teacher_buffer is not None:
                self.teacher_buffer.clear()
            teacher_finished = teacher_mode and not self._using_teacher()
            if teacher_finished:
                self._finish_teacher_phase()
            if (
                self.global_steps - self.last_checkpoint_steps
                >= self.config.ppo.checkpoint_interval_steps
            ):
                self.save_checkpoint()
            if promotion_reason is not None:
                self._advance_stage(promotion_reason)
            elif self._should_refresh_maps():
                self._refresh_stage_maps()
        if save_final_checkpoint:
            self.save_checkpoint(self.checkpoint_dir / "final.pt")
        self.writer.close()
        self.env.close()

    def request_stop(self) -> None:
        """Finish the current update and save a final checkpoint."""

        self.stop_requested = True

    def _using_teacher(self) -> bool:
        stage = self.config.curriculum[self.stage_index]
        return self.stage_steps < stage.teacher_env_steps

    def _collect_teacher_rollout(self) -> None:
        assert self.teacher_buffer is not None
        for _step in range(self.config.ppo.rollout_steps):
            action = self.teacher.act(self.env)
            self.teacher_buffer.add(self.observation["drones"], action)
            next_observation, _reward, done, info = self.env.step(action)
            if done.any().item():
                self._record_completed_episodes(done, info["metrics"])
                next_observation, _ = self.env.reset_done(done)
            self.observation = next_observation
        self.model.train()

    def _finish_teacher_phase(self) -> None:
        """Start autonomous PPO on fresh episodes with no teacher KPI carryover."""

        self.recent_success.clear()
        self.recent_collision.clear()
        self.recent_lateness.clear()
        self.promotion_qualification_steps = 0
        self.observation, _ = self.env.reset(self._stage_seed())
        self.buffer = self._new_buffer()
        self.teacher_buffer = None
        self.save_checkpoint(self.checkpoint_dir / "teacher-final.pt")
        print(
            f"teacher_removed stage={self.config.curriculum[self.stage_index].name} "
            f"stage_steps={self.stage_steps:,}; autonomous PPO begins"
        )

    def _collect_rollout(self) -> None:
        self.model.eval()
        amp_enabled = self.config.ppo.mixed_precision and self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if self.config.ppo.amp_dtype == "bfloat16" else torch.float16
        for _step in range(self.config.ppo.rollout_steps):
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ),
            ):
                action, raw_action, log_probability, value = self.model.act(self.observation)
            next_observation, reward, done, info = self.env.step(action.float())
            self.buffer.add(
                self.observation["drones"],
                raw_action,
                log_probability,
                reward * self.config.ppo.reward_scale,
                done,
                value,
            )
            if done.any().item():
                self._record_completed_episodes(done, info["metrics"])
                next_observation, _ = self.env.reset_done(done)
            self.observation = next_observation
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ),
        ):
            _, last_value = self.model(self.observation)
        self.buffer.compute_gae(
            last_value.float(), self.config.ppo.gamma, self.config.ppo.gae_lambda
        )
        self.model.train()

    def _record_completed_episodes(
        self, done: torch.Tensor, metrics: dict[str, torch.Tensor]
    ) -> None:
        indices = done.nonzero(as_tuple=False).squeeze(-1)
        success = metrics["success_rate"][indices].detach().cpu().tolist()
        collisions = (metrics["collision_count"][indices] > 0).float().detach().cpu().tolist()
        lateness = metrics["total_lateness"][indices].detach().cpu().tolist()
        self.recent_success.extend(float(value) for value in success)
        self.recent_collision.extend(float(value) for value in collisions)
        self.recent_lateness.extend(float(value) for value in lateness)

    def _log_update(
        self,
        metrics: PPOUpdateMetrics | None,
        rollout_seconds: float,
        update_seconds: float,
        learning_rate: float,
        training_started: float,
        teacher_loss: float | None = None,
    ) -> None:
        samples = self.config.ppo.rollout_steps * self.config.num_envs
        total_seconds = rollout_seconds + update_seconds
        stage = self.config.curriculum[self.stage_index]
        success = _mean(self.recent_success)
        collision = _mean(self.recent_collision)
        lateness = _mean(self.recent_lateness)
        values = {
            "global_steps": self.global_steps,
            "update": self.update_index,
            "stage": stage.name,
            "stage_index": self.stage_index,
            "stage_steps": self.stage_steps,
            "samples_per_second": samples / max(total_seconds, 1e-6),
            "rollout_seconds": rollout_seconds,
            "update_seconds": update_seconds,
            "phase": "teacher" if teacher_loss is not None else "ppo",
            "teacher_loss": teacher_loss,
            "policy_loss": metrics.policy_loss if metrics else None,
            "value_loss": metrics.value_loss if metrics else None,
            "entropy": metrics.entropy if metrics else None,
            "approximate_kl": metrics.approximate_kl if metrics else None,
            "clip_fraction": metrics.clip_fraction if metrics else None,
            "grad_norm": metrics.grad_norm if metrics else None,
            "learning_rate": learning_rate,
            "recent_success": success,
            "recent_collision": collision,
            "recent_lateness": lateness,
            "promotion_qualification_steps": self.promotion_qualification_steps,
            "promotion_hold_steps": stage.promotion_hold_steps,
            "promotion_progress": min(
                self.promotion_qualification_steps / stage.promotion_hold_steps, 1.0
            ),
            "wall_seconds": time.perf_counter() - training_started,
        }
        for key, value in values.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, self.global_steps)
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(values, ensure_ascii=False) + "\n")
        if self.update_index % self.config.ppo.log_interval_updates == 0:
            if teacher_loss is not None:
                print(
                    f"steps={self.global_steps:,}/{self.config.ppo.total_env_steps:,} "
                    f"update={self.update_index} stage={stage.name} phase=teacher "
                    f"teacher_steps={self.stage_steps:,}/{stage.teacher_env_steps:,} "
                    f"sps={values['samples_per_second']:.0f} imitation_loss={teacher_loss:.4f} "
                    f"teacher_success={success:.3f} teacher_collision={collision:.3f}"
                )
            else:
                print(
                    f"steps={self.global_steps:,}/{self.config.ppo.total_env_steps:,} "
                    f"update={self.update_index} stage={stage.name} phase=ppo "
                    f"stage_steps={self.stage_steps:,} "
                    f"sps={values['samples_per_second']:.0f} "
                    f"loss_pi={metrics.policy_loss:.3f} loss_v={metrics.value_loss:.3f} "
                    f"entropy={metrics.entropy:.3f} kl={metrics.approximate_kl:.4f} "
                    f"clip={metrics.clip_fraction:.3f} grad={metrics.grad_norm:.3f} "
                    f"lr={learning_rate:.2e} success={success:.3f} "
                    f"collision={collision:.3f} lateness={lateness:.1f}s "
                    f"qual={self.promotion_qualification_steps:,}/{stage.promotion_hold_steps:,}"
                )

    def _assess_curriculum(self, batch_steps: int) -> str | None:
        if self.stage_index >= len(self.config.curriculum) - 1:
            self.promotion_qualification_steps = 0
            return None
        stage = self.config.curriculum[self.stage_index]
        enough_episodes = len(self.recent_success) >= min(50, self.config.num_envs)
        metric_met = (
            self.stage_steps - stage.teacher_env_steps >= stage.min_env_steps
            and enough_episodes
            and _mean(self.recent_success) >= stage.success_threshold
        )
        if metric_met:
            self.promotion_qualification_steps += batch_steps
        else:
            self.promotion_qualification_steps = 0
        if self.promotion_qualification_steps >= stage.promotion_hold_steps:
            return "sustained_quality"
        if stage.max_env_steps > 0 and self.stage_steps >= stage.max_env_steps:
            return "safety_limit"
        return None

    def _advance_stage(self, reason: str) -> None:
        previous_stage = self.config.curriculum[self.stage_index]
        previous_success = _mean(self.recent_success)
        qualified_steps = self.promotion_qualification_steps
        self.save_checkpoint()
        self.env.close()
        self.stage_index += 1
        self.stage_steps = 0
        self.promotion_qualification_steps = 0
        self.map_refresh_index = 0
        self.recent_success.clear()
        self.recent_collision.clear()
        self.recent_lateness.clear()
        self.env = self._build_stage_env()
        self.observation, _ = self.env.reset(self._stage_seed())
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        print(
            f"advanced_to_stage={self.config.curriculum[self.stage_index].name} "
            f"from={previous_stage.name} reason={reason} success={previous_success:.3f} "
            f"threshold={previous_stage.success_threshold:.3f} "
            f"sustained_steps={qualified_steps:,}"
        )

    def _should_refresh_maps(self) -> bool:
        next_refresh = (self.map_refresh_index + 1) * self.config.map_refresh_interval_steps
        return self.stage_steps >= next_refresh

    def _refresh_stage_maps(self) -> None:
        self.env.close()
        self.map_refresh_index += 1
        self.env = self._build_stage_env()
        seed = self._stage_seed()
        self.observation, _ = self.env.reset(seed)
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        print(
            f"refreshed_maps stage={self.config.curriculum[self.stage_index].name} "
            f"batch={self.map_refresh_index} seed={seed}"
        )

    def _build_stage_env(self):
        stage = self.config.curriculum[self.stage_index]
        return build_curriculum_env(
            stage,
            self.config.num_envs,
            self._stage_seed(),
            self.device,
        )

    def _stage_seed(self) -> int:
        return self.config.seed + self.stage_index * 100_000 + self.map_refresh_index * 10_000_000

    def _new_buffer(self) -> RolloutBuffer:
        return RolloutBuffer(
            self.config.ppo.rollout_steps,
            self.config.num_envs,
            self.env.max_drones,
            self.config.model.drone_state_size,
            self.observation["map_feat"],
            self.observation["drone_mask"],
        )

    def _new_teacher_buffer(self) -> TeacherBuffer:
        return TeacherBuffer(
            self.config.ppo.rollout_steps,
            self.config.num_envs,
            self.env.max_drones,
            self.config.model.drone_state_size,
            self.observation["map_feat"],
            self.observation["drone_mask"],
        )

    def _resolve_minibatch_size(self) -> int:
        configured = self.config.ppo.minibatch_size
        if not self.config.ppo.auto_minibatch:
            return configured
        memory = None
        if self.device.type == "cuda":
            memory = torch.cuda.get_device_properties(self.device).total_memory
        return automatic_minibatch_size(configured, memory)

    def save_checkpoint(self, path: str | Path | None = None) -> Path:
        destination = Path(path) if path else self.checkpoint_dir / f"step-{self.global_steps}.pt"
        state = {
            "version": 1,
            "config": self.config.to_dict(),
            "model": self.model.state_dict(),
            "ppo": self.ppo.state_dict(),
            "global_steps": self.global_steps,
            "update_index": self.update_index,
            "stage_index": self.stage_index,
            "stage_steps": self.stage_steps,
            "promotion_qualification_steps": self.promotion_qualification_steps,
            "map_refresh_index": self.map_refresh_index,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary = destination.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(destination)
        self.last_checkpoint_steps = self.global_steps
        print(f"checkpoint_saved={destination} steps={self.global_steps:,}")
        return destination

    def load_checkpoint(self, path: str | Path) -> None:
        state: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.ppo.load_state_dict(state["ppo"])
        self.global_steps = int(state["global_steps"])
        self.update_index = int(state["update_index"])
        loaded_stage = int(state["stage_index"])
        loaded_refresh = int(state.get("map_refresh_index", 0))
        self.stage_steps = int(state["stage_steps"])
        self.promotion_qualification_steps = int(state.get("promotion_qualification_steps", 0))
        if loaded_stage != self.stage_index or loaded_refresh != self.map_refresh_index:
            self.env.close()
            self.stage_index = loaded_stage
            self.map_refresh_index = loaded_refresh
            self.env = self._build_stage_env()
            self.observation, _ = self.env.reset(self._stage_seed())
            self.buffer = self._new_buffer()
            self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        elif not self._using_teacher():
            self.teacher_buffer = None
        torch.set_rng_state(state["torch_rng"].cpu())
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean(values: deque[float]) -> float:
    return sum(values) / len(values) if values else 0.0
