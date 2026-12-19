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
from dronesim.sim.planners import EnvController, SpatioTemporalPlannerController
from dronesim.training.buffer import RolloutBuffer, TeacherBuffer
from dronesim.training.config import (
    TrainingConfig,
    automatic_minibatch_size,
    config_differences,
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
        self.teacher_failure_path = self.run_dir / "teacher_failed.json"
        self.model = CloudBrainActorCritic(config.model).to(self.device)
        self.ppo = PPOOptimizer(self.model, config.ppo, self.device)
        self._teachers: dict[str, EnvController] = {}
        self.global_steps = 0
        self.update_index = 0
        self.stage_index = 0
        self.stage_steps = 0
        self.promotion_qualification_steps = 0
        self.map_refresh_index = 0
        self.last_map_refresh_steps = 0
        self.teacher_completed = False
        self.teacher_end_steps = 0
        self.ppo_stage_steps = 0
        self.critic_warmup_remaining = 0
        self.last_student_eval_steps = 0
        self.best_student_score = -1.0
        self.student_evaluation: dict[str, float] = {}
        self.teacher_control_probability = 1.0
        self.critic_pretrain_loss: float | None = None
        self.stop_requested = False
        self.last_checkpoint_steps = 0
        self.recent_success: deque[float] = deque(maxlen=200)
        self.recent_collision: deque[float] = deque(maxlen=200)
        self.recent_lateness: deque[float] = deque(maxlen=200)
        self.recent_diagnostics = {
            key: deque(maxlen=200) for key in (
                "return", "discounted_return", "timeout", "terminated", "truncated",
                "boundary", "altitude", "safety_cost",
                "deadline_miss_rate", "accumulated_overdue", "never_airborne",
                "episode_seconds", "horizontal_speed", "height",
            )
        }
        self.env = self._build_stage_env()
        self.observation, _ = self.env.reset(self._stage_seed())
        self.minibatch_size = self._resolve_minibatch_size()
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        self._reset_episode_tracking()

    def train(self, max_updates: int | None = None, save_final_checkpoint: bool = True) -> None:
        started = time.perf_counter()
        # Record the effective configuration (after CLI overrides) for reproducibility. Written
        # only once training starts, so a rejected resume cannot overwrite the original record.
        (self.run_dir / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.teacher_failure_path.unlink(missing_ok=True)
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
            warming_critic = not teacher_mode and self.critic_warmup_remaining > 0
            transition = self._transition_fraction()
            learning_rate = self.ppo.set_progress(
                self.global_steps, 1.0 if teacher_mode else transition, adaptive=not teacher_mode
            )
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
                self.critic_pretrain_loss = self.ppo.pretrain_value(
                    self.buffer, self.minibatch_size
                ).value_loss
            else:
                self.critic_pretrain_loss = None
                if warming_critic:
                    update_metrics = self.ppo.pretrain_value(self.buffer, self.minibatch_size)
                    self.critic_warmup_remaining -= 1
                else:
                    observed_cost = (
                        _mean(self.recent_diagnostics["safety_cost"])
                        if self.recent_diagnostics["safety_cost"]
                        else None
                    )
                    update_metrics = self.ppo.update(
                        self.buffer,
                        self.minibatch_size,
                        imitation_coefficient=self._imitation_coefficient(),
                        observed_episode_cost=observed_cost,
                    )
                teacher_loss = None
            update_seconds = time.perf_counter() - update_started
            batch_steps = self.config.ppo.rollout_steps * self.config.num_envs
            self.global_steps += batch_steps
            self.stage_steps += batch_steps
            self.update_index += 1
            if not teacher_mode:
                self.ppo_stage_steps += batch_steps
            teacher_ready = self._check_student(teacher_mode)
            promotion_reason = (
                None if teacher_mode or warming_critic else self._assess_curriculum(batch_steps)
            )
            self._log_update(
                update_metrics,
                rollout_seconds,
                update_seconds,
                learning_rate,
                started,
                teacher_loss=teacher_loss,
                phase="critic_warmup" if warming_critic else None,
            )
            self.buffer.clear()
            if self.teacher_buffer is not None:
                self.teacher_buffer.clear()
            if teacher_ready:
                self._finish_teacher_phase()
            elif teacher_mode:
                self._enforce_teacher_limit()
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
        return stage.teacher_env_steps > 0 and not self.teacher_completed

    @property
    def teacher(self) -> EnvController:
        """The controller that labels states in the current curriculum stage."""
        name = self.config.curriculum[self.stage_index].teacher
        if name not in self._teachers:
            self._teachers[name] = (
                SpatioTemporalPlannerController(replan=True, grid_resolution=48)
                if name == "planner"
                else RuleBasedController()
            )
        return self._teachers[name]

    def _transition_fraction(self) -> float:
        if not self.config.ppo.transition_env_steps:
            return 1.0
        return min(1.0, self.ppo_stage_steps / self.config.ppo.transition_env_steps)

    def _imitation_coefficient(self) -> float:
        stage = self.config.curriculum[self.stage_index]
        if not stage.teacher_env_steps:
            return 0.0
        return self.config.ppo.transition_imitation_coefficient * (1 - self._transition_fraction())

    def _check_student(self, teacher_mode: bool) -> bool:
        stage = self.config.curriculum[self.stage_index]
        if self.stop_requested or (teacher_mode and self.stage_steps < stage.teacher_env_steps):
            return False
        interval = (
            stage.teacher_eval_interval_steps if teacher_mode
            else self.config.evaluation_interval_steps
        )
        if not teacher_mode and self.stage_steps < interval:
            return False
        if self.last_student_eval_steps and (
            self.stage_steps - self.last_student_eval_steps < interval
        ):
            return False
        evaluation = self._evaluate_student()
        if self.stop_requested or not evaluation:
            return False
        self.last_student_eval_steps = self.stage_steps
        self.student_evaluation = evaluation
        score = min(self.student_evaluation.values())
        if score > self.best_student_score:
            self.best_student_score = score
            self.save_checkpoint(self.checkpoint_dir / "best-student.pt")
        threshold = stage.success_threshold
        if teacher_mode and stage.teacher_success_threshold:
            threshold = stage.teacher_success_threshold
        print(
            f"student_evaluated steps={self.global_steps:,} "
            + " ".join(f"{key}={value:.3f}" for key, value in self.student_evaluation.items())
            + f" threshold={threshold:.3f}"
        )
        return teacher_mode and score >= threshold

    @torch.no_grad()
    def _evaluate_student(self) -> dict[str, float]:
        """Test complete independent episodes, preserving training RNG and env state."""
        stage = self.config.curriculum[self.stage_index]
        count = min(self.config.evaluation_num_envs, self.config.num_envs)
        results = {}
        devices = [self.device.index] if self.device.type == "cuda" else []
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.config.seed + self.stage_index + 2_000_000_000)
                seeds = {
                    "train": self._stage_seed(),
                    "heldout": self.config.seed + self.stage_index * 100_000 + 1_000_000,
                }
                for split, seed in seeds.items():
                    env = build_curriculum_env(
                        stage,
                        count,
                        seed,
                        self.device,
                        local_obs_grid_size=self.config.model.local_obs_grid_size,
                        local_obs_radius_m=self.config.model.local_obs_radius_m,
                        reward=self.config.reward,
                        perturbation=self.config.perturbation,
                    )
                    try:
                        for mode in ("deterministic", "sampled"):
                            observation, _ = env.reset(seed)
                            for _ in range(env.config.max_episode_steps):
                                if self.stop_requested:
                                    return {}
                                with torch.autocast(
                                    self.device.type, dtype=self.ppo.amp_dtype,
                                    enabled=self.ppo.amp_enabled,
                                ):
                                    action, _, _, _ = self.model.act(
                                        observation, deterministic=mode == "deterministic"
                                    )
                                observation, _, done, _ = env.step(action.float())
                                if done.all().item():
                                    break
                            results[f"student_{split}_{mode}_success"] = float(
                                env.metrics()["success_rate"].mean()
                            )
                    finally:
                        env.close()
        finally:
            self.model.train(was_training)
        return results

    def _collect_teacher_rollout(self) -> None:
        assert self.teacher_buffer is not None
        stage = self.config.curriculum[self.stage_index]
        progress = min(1.0, self.stage_steps / max(1, stage.teacher_env_steps))
        self.teacher_control_probability = 1 - progress * (
            1 - stage.teacher_min_control_probability
        )
        self.model.eval()
        per_agent = self.config.model.per_agent_critic
        cost_critic = self.config.model.cost_critic
        track_cost = self.config.ppo.cost_constraint_enabled
        for _step in range(self.config.ppo.rollout_steps):
            teacher_action = self.teacher.act(self.env)
            # Query the teacher on visited student states as well as expert states.
            with torch.no_grad(), torch.autocast(
                self.device.type, dtype=self.ppo.amp_dtype, enabled=self.ppo.amp_enabled
            ):
                if per_agent or cost_critic:
                    (
                        student_action,
                        raw,
                        log_probability,
                        value,
                        agent_value,
                        cost_value,
                    ) = self.model.act_extended(self.observation)
                else:
                    student_action, raw, log_probability, value = self.model.act(self.observation)
                    agent_value = None
                    cost_value = None
            use_teacher = torch.rand(
                (self.config.num_envs, 1, 1), device=self.device
            ) < self.teacher_control_probability
            action = torch.where(use_teacher, teacher_action, student_action.float())
            local_map = self.observation.get("local_map")
            self.teacher_buffer.add(
                self.observation["drones"], teacher_action, local_maps=local_map
            )
            next_observation, reward, done, info = self.env.step(action)
            terminated = info.get("terminated", done)
            truncated = info.get("truncated", torch.zeros_like(done))
            trunc_boot, agent_trunc_boot, cost_trunc_boot = self._truncated_bootstrap(
                next_observation, truncated
            )
            agent_rewards = info.get("agent_rewards")
            step_cost = self._step_safety_cost(info["events"]) if track_cost else None
            # These targets train only the critic head(s), never PPO importance ratios.
            self.buffer.add(
                self.observation["drones"], raw, log_probability,
                reward * self.config.ppo.reward_scale, done, value,
                terminated=terminated,
                truncated=truncated,
                truncated_bootstrap_values=trunc_boot,
                agent_rewards=(
                    agent_rewards * self.config.ppo.reward_scale
                    if per_agent and agent_rewards is not None
                    else None
                ),
                agent_values=agent_value,
                agent_truncated_bootstrap_values=agent_trunc_boot,
                local_maps=local_map,
                costs=step_cost,
                cost_values=cost_value,
                cost_truncated_bootstrap_values=cost_trunc_boot,
            )
            self._track_episode_step(reward, step_cost)
            if done.any().item():
                self._record_completed_episodes(done, info["metrics"], info["events"])
                next_observation, _ = self.env.reset_done(done)
            self.observation = next_observation
        self._bootstrap_buffer()
        self.model.train()

    def _enforce_teacher_limit(self) -> None:
        """End the run when the student cannot pass, instead of imitating until the budget ends.

        The unqualified student is never promoted: removing the teacher by step count alone is
        what caused the first training collapse.
        """
        stage = self.config.curriculum[self.stage_index]
        if not stage.teacher_max_env_steps or self.stage_steps < stage.teacher_max_env_steps:
            return
        self.stop_requested = True
        outcome = {
            "stage": stage.name,
            "stage_steps": self.stage_steps,
            "global_steps": self.global_steps,
            "best_student_score": self.best_student_score,
            "required_score": stage.teacher_success_threshold or stage.success_threshold,
            "last_evaluation": self.student_evaluation,
        }
        self.teacher_failure_path.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        print(
            f"teacher_limit_reached stage={stage.name} stage_steps={self.stage_steps:,} "
            f"best_student={self.best_student_score:.3f} required={outcome['required_score']:.3f}; "
            "stopping, best-student.pt keeps the best student"
        )

    def _finish_teacher_phase(self) -> None:
        """Start autonomous PPO on fresh episodes with no teacher KPI carryover."""

        self.teacher_completed = True
        self.teacher_end_steps = self.stage_steps
        self.ppo_stage_steps = 0
        self.critic_warmup_remaining = self.config.ppo.critic_warmup_updates
        self._clear_recent_episodes()
        self.promotion_qualification_steps = 0
        self.observation, _ = self.env.reset(self._stage_seed())
        self.buffer = self._new_buffer()
        self.teacher_buffer = None
        self.last_map_refresh_steps = self.stage_steps
        self._reset_episode_tracking()
        self.save_checkpoint(self.checkpoint_dir / "teacher-final.pt")
        print(
            f"teacher_removed stage={self.config.curriculum[self.stage_index].name} "
            f"stage_steps={self.stage_steps:,}; student passed closed-loop evaluation; "
            f"critic_warmup_updates={self.critic_warmup_remaining}"
        )

    def _collect_rollout(self) -> None:
        self.model.eval()
        amp_enabled = self.config.ppo.mixed_precision and self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if self.config.ppo.amp_dtype == "bfloat16" else torch.float16
        per_agent = self.config.model.per_agent_critic
        cost_critic = self.config.model.cost_critic
        track_cost = self.config.ppo.cost_constraint_enabled
        for _step in range(self.config.ppo.rollout_steps):
            teacher_action = (
                self.teacher.act(self.env) if self._imitation_coefficient() > 0 else None
            )
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ),
            ):
                if per_agent or cost_critic:
                    (
                        action,
                        raw_action,
                        log_probability,
                        value,
                        agent_value,
                        cost_value,
                    ) = self.model.act_extended(self.observation)
                else:
                    action, raw_action, log_probability, value = self.model.act(self.observation)
                    agent_value = None
                    cost_value = None
            local_map = self.observation.get("local_map")
            next_observation, reward, done, info = self.env.step(action.float())
            terminated = info.get("terminated", done)
            truncated = info.get("truncated", torch.zeros_like(done))
            trunc_boot, agent_trunc_boot, cost_trunc_boot = self._truncated_bootstrap(
                next_observation, truncated
            )
            agent_rewards = info.get("agent_rewards")
            step_cost = self._step_safety_cost(info["events"]) if track_cost else None
            self.buffer.add(
                self.observation["drones"],
                raw_action,
                log_probability,
                reward * self.config.ppo.reward_scale,
                done,
                value,
                teacher_actions=teacher_action,
                terminated=terminated,
                truncated=truncated,
                truncated_bootstrap_values=trunc_boot,
                agent_rewards=(
                    agent_rewards * self.config.ppo.reward_scale
                    if per_agent and agent_rewards is not None
                    else None
                ),
                agent_values=agent_value,
                agent_truncated_bootstrap_values=agent_trunc_boot,
                local_maps=local_map,
                costs=step_cost,
                cost_values=cost_value,
                cost_truncated_bootstrap_values=cost_trunc_boot,
            )
            self._track_episode_step(reward, step_cost)
            if done.any().item():
                self._record_completed_episodes(done, info["metrics"], info["events"])
                next_observation, _ = self.env.reset_done(done)
            self.observation = next_observation
        self._bootstrap_buffer()
        self.model.train()

    def _step_safety_cost(self, events: dict[str, torch.Tensor]) -> torch.Tensor:
        """Non-negative per-env safety cost for constrained PPO (events + risk)."""
        cost = (
            events["collision"].any(dim=1).float()
            + events["no_fly_violation"].any(dim=1).float()
            + events["altitude_violation"].any(dim=1).float()
            + events["boundary_violation"].any(dim=1).float()
            + events["separation_risk_cost"].sum(dim=1).float()
            + events["no_fly_risk_cost"].sum(dim=1).float()
        )
        if not self.env.config.reward.separation_risk_enabled:
            cost = cost + events["separation_violation"].any(dim=1).float() * self.env.dt
        return cost

    def _truncated_bootstrap(
        self, pre_reset_observation: dict[str, torch.Tensor], truncated: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not truncated.any().item():
            return None, None, None
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.ppo.amp_dtype,
                enabled=self.ppo.amp_enabled,
            ),
        ):
            _, team_values, agent_values, cost_values = self.model.forward_extended(
                pre_reset_observation
            )
        final_value = team_values[:, 0].float()
        team_boot = torch.where(truncated, final_value, torch.zeros_like(final_value))
        agent_boot = None
        if agent_values is not None:
            av = agent_values.float()
            agent_boot = torch.where(truncated[:, None], av, torch.zeros_like(av))
        cost_boot = None
        if cost_values is not None:
            cv = cost_values.float()
            cost_boot = torch.where(truncated, cv, torch.zeros_like(cv))
        return team_boot, agent_boot, cost_boot

    def _bootstrap_buffer(self) -> None:
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.ppo.amp_dtype,
                enabled=self.ppo.amp_enabled,
            ),
        ):
            _, team_values, agent_values, cost_values = self.model.forward_extended(
                self.observation
            )
        self.buffer.compute_gae(
            team_values[:, 0].float(),
            self.config.ppo.gamma,
            self.config.ppo.gae_lambda,
            self.config.model.auxiliary_horizon,
            last_agent_values=agent_values.float() if agent_values is not None else None,
            last_cost_value=cost_values.float() if cost_values is not None else None,
        )

    def _reset_episode_tracking(self) -> None:
        self.running_return = torch.zeros(self.config.num_envs, device=self.device)
        self.running_discounted_return = torch.zeros_like(self.running_return)
        self.running_discount = torch.ones_like(self.running_return)
        self.running_speed = torch.zeros_like(self.running_return)
        self.running_height = torch.zeros_like(self.running_return)
        self.running_safety_cost = torch.zeros_like(self.running_return)

    def _track_episode_step(
        self, reward: torch.Tensor, safety_cost: torch.Tensor | None = None
    ) -> None:
        self.running_return += reward
        self.running_discounted_return += self.running_discount * reward
        self.running_discount *= self.config.ppo.gamma
        if safety_cost is not None:
            self.running_safety_cost += safety_cost
        mask = self.env.scenario_batch.drone_mask
        count = mask.sum(1).clamp_min(1)
        speed = torch.linalg.vector_norm(self.env.velocities[..., :2], dim=-1)
        self.running_speed += (speed * mask).sum(1) / count
        self.running_height += (self.env.positions[..., 2] * mask).sum(1) / count

    def _clear_recent_episodes(self) -> None:
        self.recent_success.clear()
        self.recent_collision.clear()
        self.recent_lateness.clear()
        for values in self.recent_diagnostics.values():
            values.clear()

    def _record_completed_episodes(
        self, done: torch.Tensor, metrics: dict[str, torch.Tensor],
        events: dict[str, torch.Tensor],
    ) -> None:
        indices = done.nonzero(as_tuple=False).squeeze(-1)
        success = metrics["success_rate"][indices].detach().cpu().tolist()
        collisions = (metrics["collision_count"][indices] > 0).float().detach().cpu().tolist()
        lateness = metrics["total_lateness"][indices].detach().cpu().tolist()
        self.recent_success.extend(float(value) for value in success)
        self.recent_collision.extend(float(value) for value in collisions)
        self.recent_lateness.extend(float(value) for value in lateness)
        diagnostics = {
            "return": self.running_return,
            "discounted_return": self.running_discounted_return,
            "timeout": events["timeout"].float(),
            "terminated": events.get("terminated", done).float(),
            "truncated": events.get("truncated", torch.zeros_like(done)).float(),
            "boundary": (metrics["boundary_violation_count"] > 0).float(),
            "altitude": (metrics["altitude_violation_count"] > 0).float(),
            "safety_cost": self.running_safety_cost,
            "deadline_miss_rate": (
                metrics["deadline_miss_count"] / metrics["total_tasks"].clamp_min(1)
            ),
            "accumulated_overdue": metrics["accumulated_overdue"],
            "never_airborne": (metrics["flight_time"] == 0).float(),
            "episode_seconds": metrics["elapsed_time"],
            "horizontal_speed": self.running_speed / self.env.step_count.clamp_min(1),
            "height": self.running_height / self.env.step_count.clamp_min(1),
        }
        for key, value in diagnostics.items():
            self.recent_diagnostics[key].extend(value[indices].detach().cpu().tolist())
        for value in (
            self.running_return, self.running_discounted_return,
            self.running_speed, self.running_height, self.running_safety_cost,
        ):
            value[done] = 0
        self.running_discount[done] = 1

    def _log_update(
        self,
        metrics: PPOUpdateMetrics | None,
        rollout_seconds: float,
        update_seconds: float,
        learning_rate: float,
        training_started: float,
        teacher_loss: float | None = None,
        phase: str | None = None,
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
            "phase": phase or ("teacher" if teacher_loss is not None else "ppo"),
            "teacher_loss": teacher_loss,
            "policy_loss": metrics.policy_loss if metrics else None,
            "value_loss": metrics.value_loss if metrics else None,
            "short_value_loss": metrics.short_value_loss if metrics else None,
            "agent_value_loss": metrics.agent_value_loss if metrics else None,
            "cost_value_loss": metrics.cost_value_loss if metrics else None,
            "mean_safety_cost": metrics.mean_safety_cost if metrics else None,
            "lagrange_multiplier": metrics.lagrange_multiplier if metrics else None,
            "entropy": metrics.entropy if metrics else None,
            "approximate_kl": metrics.approximate_kl if metrics else None,
            "clip_fraction": metrics.clip_fraction if metrics else None,
            "grad_norm": metrics.grad_norm if metrics else None,
            "post_update_kl": metrics.post_update_kl if metrics else None,
            "optimizer_steps": metrics.optimizer_steps if metrics else None,
            "ppo_imitation_loss": metrics.imitation_loss if metrics else None,
            "ppo_stage_steps": self.ppo_stage_steps,
            "teacher_control_probability": self.teacher_control_probability,
            "critic_pretrain_loss": self.critic_pretrain_loss,
            "critic_warmup_remaining": self.critic_warmup_remaining,
            "completed_episodes": len(self.recent_success),
            "learning_rate": learning_rate,
            "learning_rate_scale": self.ppo.learning_rate_scale,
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
        values.update({
            f"recent_{key}": _mean(value) for key, value in self.recent_diagnostics.items()
        })
        values["recent_scaled_discounted_return"] = (
            values["recent_discounted_return"] * self.config.ppo.reward_scale
        )
        values.update(self.student_evaluation)
        values["student_evaluation_stage_steps"] = self.last_student_eval_steps
        std = self.model.distribution(self.model.log_std.new_zeros(1, 1, 3)).stddev.flatten()
        for index, name in enumerate(("heading", "horizontal", "vertical")):
            values[f"action_std_{name}"] = float(std[index].detach())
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
                    f"mixed_success={success:.3f} mixed_collision={collision:.3f} "
                    f"teacher_probability={self.teacher_control_probability:.2f}"
                )
            else:
                print(
                    f"steps={self.global_steps:,}/{self.config.ppo.total_env_steps:,} "
                    f"update={self.update_index} stage={stage.name} phase={values['phase']} "
                    f"stage_steps={self.stage_steps:,} "
                    f"sps={values['samples_per_second']:.0f} "
                    f"loss_pi={metrics.policy_loss:.3f} loss_v={metrics.value_loss:.3f} "
                    f"entropy={metrics.entropy:.3f} kl={metrics.approximate_kl:.4f} "
                    f"clip={metrics.clip_fraction:.3f} grad={metrics.grad_norm:.3f} "
                    f"lr={learning_rate:.2e} success={success:.3f} "
                    f"collision={collision:.3f} lateness={lateness:.1f}s "
                    f"timeout={values['recent_timeout']:.3f} "
                    f"boundary={values['recent_boundary']:.3f} "
                    f"overdue={values['recent_deadline_miss_rate']:.3f} "
                    f"return={values['recent_return']:.1f} "
                    f"post_kl={values['post_update_kl']:.4f} "
                    f"qual={self.promotion_qualification_steps:,}/{stage.promotion_hold_steps:,}"
                )

    def _assess_curriculum(self, batch_steps: int) -> str | None:
        if self.stage_index >= len(self.config.curriculum) - 1:
            self.promotion_qualification_steps = 0
            return None
        stage = self.config.curriculum[self.stage_index]
        enough_episodes = len(self.recent_success) >= min(50, self.config.num_envs)
        metric_met = (
            self.ppo_stage_steps >= stage.min_env_steps
            and enough_episodes
            and _mean(self.recent_success) >= stage.success_threshold
        )
        if metric_met:
            self.promotion_qualification_steps += batch_steps
        else:
            self.promotion_qualification_steps = 0
        if self.promotion_qualification_steps >= stage.promotion_hold_steps:
            return "sustained_quality"
        # Teacher steps have their own limit; counting them here could promote a student
        # that has had little or no autonomous training.
        if stage.max_env_steps > 0 and self.ppo_stage_steps >= stage.max_env_steps:
            return "safety_limit"
        return None

    def _advance_stage(self, reason: str) -> None:
        previous_stage = self.config.curriculum[self.stage_index]
        previous_success = _mean(self.recent_success)
        qualified_steps = self.promotion_qualification_steps
        self.save_checkpoint()
        self.env.close()
        self.model.invalidate_map_cache()
        self.stage_index += 1
        self.stage_steps = 0
        self.promotion_qualification_steps = 0
        self.map_refresh_index = 0
        self.last_map_refresh_steps = 0
        self.teacher_completed = False
        self.teacher_end_steps = 0
        self.ppo_stage_steps = 0
        self.critic_warmup_remaining = 0
        self.last_student_eval_steps = 0
        self.best_student_score = -1.0
        self.student_evaluation = {}
        self._clear_recent_episodes()
        self.env = self._build_stage_env()
        self.observation, _ = self.env.reset(self._stage_seed())
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        self._reset_episode_tracking()
        print(
            f"advanced_to_stage={self.config.curriculum[self.stage_index].name} "
            f"from={previous_stage.name} reason={reason} success={previous_success:.3f} "
            f"threshold={previous_stage.success_threshold:.3f} "
            f"sustained_steps={qualified_steps:,}"
        )

    def _should_refresh_maps(self) -> bool:
        stage = self.config.curriculum[self.stage_index]
        interval = (
            stage.teacher_map_refresh_interval_steps if self._using_teacher()
            else self.config.map_refresh_interval_steps
        )
        return self.stage_steps - self.last_map_refresh_steps >= interval

    def _refresh_stage_maps(self) -> None:
        self.env.close()
        self.model.invalidate_map_cache()
        self.map_refresh_index += 1
        self.last_map_refresh_steps = self.stage_steps
        self.env = self._build_stage_env()
        seed = self._stage_seed()
        self.observation, _ = self.env.reset(seed)
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        self._reset_episode_tracking()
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
            local_obs_grid_size=self.config.model.local_obs_grid_size,
            local_obs_radius_m=self.config.model.local_obs_radius_m,
            reward=self.config.reward,
            perturbation=self.config.perturbation,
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
            per_agent=self.config.model.per_agent_critic,
            local_obs_grid_size=self.config.model.local_obs_grid_size,
            track_cost=self.config.ppo.cost_constraint_enabled,
        )

    def _new_teacher_buffer(self) -> TeacherBuffer:
        return TeacherBuffer(
            self.config.ppo.rollout_steps,
            self.config.num_envs,
            self.env.max_drones,
            self.config.model.drone_state_size,
            self.observation["map_feat"],
            self.observation["drone_mask"],
            local_obs_grid_size=self.config.model.local_obs_grid_size,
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
            "version": 2,
            "model_features": {
                "map_token_grid": self.config.model.map_token_grid,
                "relation_attention": self.config.model.relation_attention,
                "auxiliary_horizon": self.config.model.auxiliary_horizon,
                "per_agent_critic": self.config.model.per_agent_critic,
                "local_obs_grid_size": self.config.model.local_obs_grid_size,
                "local_obs_radius_m": self.config.model.local_obs_radius_m,
                "cache_map_features": self.config.model.cache_map_features,
                "cost_critic": self.config.model.cost_critic,
                "credit_assignment_mode": self.config.ppo.credit_assignment_mode,
                "cost_constraint_enabled": self.config.ppo.cost_constraint_enabled,
            },
            "config": self.config.to_dict(),
            "model": self.model.state_dict(),
            "ppo": self.ppo.state_dict(),
            "global_steps": self.global_steps,
            "update_index": self.update_index,
            "stage_index": self.stage_index,
            "stage_steps": self.stage_steps,
            "promotion_qualification_steps": self.promotion_qualification_steps,
            "map_refresh_index": self.map_refresh_index,
            "last_map_refresh_steps": self.last_map_refresh_steps,
            "teacher_completed": self.teacher_completed,
            "teacher_end_steps": self.teacher_end_steps,
            "ppo_stage_steps": self.ppo_stage_steps,
            "critic_warmup_remaining": self.critic_warmup_remaining,
            "last_student_eval_steps": self.last_student_eval_steps,
            "best_student_score": self.best_student_score,
            "student_evaluation": self.student_evaluation,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary = destination.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(destination)
        if path is None:
            self.last_checkpoint_steps = self.global_steps
        print(f"checkpoint_saved={destination} steps={self.global_steps:,}")
        return destination

    def load_checkpoint(self, path: str | Path, *, allow_config_change: bool = False) -> None:
        """Continue a run exactly, or with `allow_config_change` branch a new one from it."""
        state: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        if state.get("version") != 2:
            raise ValueError(
                "Legacy checkpoint: use --warm-start to retrain with student validation"
            )
        differences = config_differences(state["config"], self.config) if "config" in state else []
        if differences:
            listing = "\n  ".join(differences)
            if not allow_config_change:
                raise ValueError(
                    "Checkpoint comes from a different experiment; its counters and results would "
                    f"not be comparable:\n  {listing}\nUse a new run directory, or pass "
                    "--allow-config-change to branch from it deliberately"
                )
            print(f"branching with changed settings:\n  {listing}")
        self.model.load_policy_weights(state["model"])
        self.model.constrain_action_std()
        self.ppo.load_state_dict(state["ppo"])
        self.global_steps = int(state["global_steps"])
        self.update_index = int(state["update_index"])
        loaded_stage = int(state["stage_index"])
        loaded_refresh = int(state.get("map_refresh_index", 0))
        self.stage_steps = int(state["stage_steps"])
        self.promotion_qualification_steps = int(state.get("promotion_qualification_steps", 0))
        for key in (
            "last_map_refresh_steps", "teacher_end_steps", "ppo_stage_steps",
            "critic_warmup_remaining", "last_student_eval_steps",
        ):
            setattr(self, key, int(state[key]))
        self.teacher_completed = bool(state["teacher_completed"])
        self.best_student_score = float(state["best_student_score"])
        self.student_evaluation = dict(state["student_evaluation"])
        self.last_checkpoint_steps = self.global_steps
        self.env.close()
        self.stage_index = loaded_stage
        self.map_refresh_index = loaded_refresh
        self.env = self._build_stage_env()
        self.observation, _ = self.env.reset(self._stage_seed())
        self.buffer = self._new_buffer()
        self.teacher_buffer = self._new_teacher_buffer() if self._using_teacher() else None
        self._clear_recent_episodes()
        self._reset_episode_tracking()
        torch.set_rng_state(state["torch_rng"].cpu())
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            # map_location moves the saved states onto the GPU; the setter needs CPU bytes.
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])

    def warm_start(self, path: str | Path) -> None:
        """Reuse actor weights with fresh optimizer, exploration, counters and gate."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_policy_weights(state["model"], warm_start=True)
        self.model.constrain_action_std(reset=True)
        print(f"warm_started={path}; optimizer and student validation start fresh")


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
