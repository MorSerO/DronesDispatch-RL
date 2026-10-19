from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from dronesim.sim.config import RewardConfig, SimulatorConfig
from dronesim.sim.env import FlightPhase, TensorDroneEnv
from dronesim.training.buffer import RolloutBuffer
from dronesim.training.config import CurriculumStage, ModelConfig, PPOConfig, TrainingConfig
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.evaluate import evaluate_checkpoint
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer
from dronesim.training.trainer import PPOTrainer


def configuration(directory: str, **ppo_overrides) -> TrainingConfig:
    return TrainingConfig(
        device="cpu", num_envs=2, run_dir=directory, evaluation_num_envs=2,
        model=ModelConfig(
            d_model=32, num_layers=1, num_heads=4,
            dim_feedforward=64, head_hidden_size=16,
        ),
        ppo=replace(PPOConfig(
            total_env_steps=16, rollout_steps=1, update_epochs=1,
            minibatch_size=2, auto_minibatch=False, mixed_precision=False,
            critic_warmup_updates=1,
        ), **ppo_overrides),
        curriculum=(CurriculumStage(
            name="gate", map_size=120, drones=1, pads=2,
            buildings=0, no_fly_zones=0, tasks_per_drone=1,
            episode_seconds=0.1, teacher_env_steps=2,
            teacher_eval_interval_steps=1,
        ),),
    )


def scores(sampled_success: float) -> dict[str, float]:
    return {
        f"student_{split}_{mode}_success": (
            sampled_success if mode == "sampled" else 1.0
        )
        for split in ("train", "heldout") for mode in ("deterministic", "sampled")
    }


def rollout(model: CloudBrainActorCritic) -> RolloutBuffer:
    maps = torch.zeros(2, 4, 64, 64)
    mask = torch.ones(2, 1, dtype=torch.bool)
    buffer = RolloutBuffer(2, 2, 1, 22, maps, mask)
    for _ in range(2):
        observation = {"map_feat": maps, "drone_mask": mask, "drones": torch.randn(2, 1, 22)}
        action, raw, log_probability, value = model.act(observation)
        buffer.add(
            observation["drones"], raw, log_probability,
            torch.ones(2), torch.ones(2, dtype=torch.bool), value,
            teacher_actions=action,
        )
    buffer.compute_gae(torch.zeros(2), 0.9995, 0.98)
    return buffer


class TrainingStabilityTests(unittest.TestCase):
    def test_teacher_labels_are_queried_even_when_student_executes(self) -> None:
        with TemporaryDirectory() as directory:
            config = configuration(directory)
            config = replace(config, curriculum=(replace(
                config.curriculum[0], teacher_min_control_probability=0,
            ),))
            trainer = PPOTrainer(config)
            trainer.stage_steps = 2
            zero_action = torch.zeros(2, 1, 3)
            with patch.object(
                trainer.model, "act", return_value=(
                    zero_action, zero_action, torch.zeros(2, 1), torch.zeros(2),
                ),
            ), patch.object(trainer.env, "step", wraps=trainer.env.step) as step:
                trainer._collect_teacher_rollout()
            self.assertTrue(torch.equal(step.call_args.args[0], zero_action))
            self.assertTrue((trainer.teacher_buffer.actions[0, :, :, 2] > 0).all())
            trainer.writer.close()
            trainer.env.close()

    def test_checkpoint_evaluation_uses_unique_complete_scenario_waves(self) -> None:
        with TemporaryDirectory() as directory:
            config = configuration(directory)
            path = Path(directory) / "weights.pt"
            model = CloudBrainActorCritic(config.model)
            torch.save({"model": model.state_dict(), "stage_index": 0}, path)
            with patch(
                "dronesim.training.evaluate.build_curriculum_env", wraps=build_curriculum_env
            ) as build:
                result = evaluate_checkpoint(
                    config, path, episodes=5, num_envs=2, seed=42,
                    device="cpu", deterministic=False,
                )
            self.assertEqual(result.episodes, 5)
            self.assertEqual(result.timeout_rate, 1)
            self.assertEqual(
                [(call.args[1], call.args[2]) for call in build.call_args_list],
                [(2, 42), (2, 42 + 2 * 1009), (1, 42 + 4 * 1009)],
            )

    def test_failed_sampled_gate_retains_teacher_and_survives_resume(self) -> None:
        with TemporaryDirectory() as directory:
            config = configuration(directory)
            trainer = PPOTrainer(config)
            with patch.object(trainer, "_evaluate_student", return_value=scores(0.5)):
                trainer.train(max_updates=2)
            self.assertTrue(trainer._using_teacher())
            self.assertFalse((Path(directory) / "checkpoints/teacher-final.pt").exists())
            resumed = PPOTrainer(config)
            resumed.load_checkpoint(Path(directory) / "checkpoints/final.pt")
            self.assertTrue(resumed._using_teacher())
            with patch.object(resumed, "_evaluate_student", return_value=scores(1.0)):
                resumed.train(max_updates=3)
            self.assertFalse(resumed._using_teacher())
            self.assertEqual(resumed.teacher_end_steps, 6)
            self.assertEqual(resumed.critic_warmup_remaining, 1)

    def test_passed_gate_resume_runs_critic_warmup_before_ppo(self) -> None:
        with TemporaryDirectory() as directory:
            config = configuration(directory)
            trainer = PPOTrainer(config)
            with patch.object(trainer, "_evaluate_student", return_value=scores(1.0)):
                trainer.train(max_updates=1)
            resumed = PPOTrainer(config)
            resumed.load_checkpoint(Path(directory) / "checkpoints/teacher-final.pt")
            policy_before = {
                key: value.clone() for key, value in resumed.model.state_dict().items()
                if not key.startswith("value_head.")
            }
            resumed.train(max_updates=2)
            for key, value in policy_before.items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[key]), key)
            continued = PPOTrainer(config)
            continued.load_checkpoint(Path(directory) / "checkpoints/final.pt")
            continued.train(max_updates=3)
            rows = [
                json.loads(line)
                for line in (Path(directory) / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["phase"] for row in rows], ["teacher", "critic_warmup", "ppo"])
            self.assertEqual(rows[1]["recent_timeout"], 1.0)
            self.assertLess(rows[1]["recent_return"], -90)
            self.assertIn("action_std_vertical", rows[2])
            self.assertIn("post_update_kl", rows[2])

    def test_evaluation_preserves_training_state_and_rng(self) -> None:
        with TemporaryDirectory() as directory:
            trainer = PPOTrainer(configuration(directory))
            before = torch.get_rng_state().clone()
            positions = trainer.env.positions.clone()
            values = trainer._evaluate_student()
            self.assertEqual(len(values), 4)
            self.assertTrue(all(value == 0 for value in values.values()))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(torch.equal(positions, trainer.env.positions))
            self.assertEqual(trainer.env.step_count.sum().item(), 0)
            self.assertTrue(trainer.model.training)
            trainer.writer.close()
            trainer.env.close()

    def test_critic_pretraining_changes_only_value_head(self) -> None:
        config = configuration("unused")
        model = CloudBrainActorCritic(config.model).eval()
        optimizer = PPOOptimizer(model, config.ppo, torch.device("cpu"))
        buffer = rollout(model)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        optimizer.pretrain_value(buffer, 2)
        self.assertTrue(any(
            not torch.equal(value, model.state_dict()[key])
            for key, value in before.items() if key.startswith("value_head.")
        ))
        for key, value in before.items():
            if not key.startswith("value_head."):
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_kl_guard_skips_update_when_old_policy_already_diverged(self) -> None:
        config = configuration("unused")
        model = CloudBrainActorCritic(config.model).eval()
        optimizer = PPOOptimizer(model, config.ppo, torch.device("cpu"))
        buffer = rollout(model)
        buffer.log_probabilities += 1
        before = {key: value.clone() for key, value in model.state_dict().items()}
        metrics = optimizer.update(buffer, 2, imitation_coefficient=0.5)
        self.assertEqual(metrics.optimizer_steps, 0)
        self.assertGreater(metrics.post_update_kl, config.ppo.target_kl)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_action_noise_starts_small_and_cannot_exceed_axis_limits(self) -> None:
        config = configuration("unused")
        model = CloudBrainActorCritic(config.model)
        self.assertTrue(torch.allclose(model.log_std.exp(), torch.tensor([0.06] * 3)))
        with torch.no_grad():
            model.log_std.fill_(2)
        maximum = torch.tensor(config.model.maximum_action_std)
        std = model.distribution(torch.zeros(1, 1, 3)).stddev[0, 0]
        self.assertTrue(torch.allclose(std, maximum))
        model.constrain_action_std()
        self.assertTrue(torch.allclose(model.log_std.exp(), maximum))

    def test_legacy_warm_start_keeps_new_critic_noise_optimizer_and_gate(self) -> None:
        with TemporaryDirectory() as directory:
            config = configuration(directory)
            source = CloudBrainActorCritic(config.model)
            with torch.no_grad():
                source.policy_head[-1].bias.fill_(0.25)
                source.value_head[-1].bias.fill_(99)
                source.log_std.fill_(-0.5)
            path = Path(directory) / "legacy.pt"
            torch.save({"version": 1, "model": source.state_dict()}, path)
            trainer = PPOTrainer(config)
            with self.assertRaisesRegex(ValueError, "warm-start"):
                trainer.load_checkpoint(path)
            trainer.warm_start(path)
            self.assertTrue(torch.equal(
                trainer.model.policy_head[-1].bias, source.policy_head[-1].bias
            ))
            self.assertEqual(trainer.model.value_head[-1].bias.item(), 0)
            self.assertTrue(torch.allclose(trainer.model.log_std.exp(), torch.tensor([0.06] * 3)))
            self.assertFalse(trainer.ppo.optimizer.state)
            self.assertEqual(trainer.global_steps, 0)
            self.assertTrue(trainer._using_teacher())
            trainer.writer.close()
            trainer.env.close()


class RewardStabilityTests(unittest.TestCase):
    def test_vertical_bobbing_does_not_reset_task_stagnation(self) -> None:
        config = configuration("unused")
        env = build_curriculum_env(config.curriculum[0], 1, 42, "cpu")
        env.positions[..., 2] = 30
        env.phase.fill_(FlightPhase.CRUISE)
        env.best_task_cost = env._navigation_cost(env.positions, env.target_positions)
        env.stationary_time.fill_(2)
        # Keep the episode running long enough to ascend and descend repeatedly.
        env.config = replace(env.config, max_episode_steps=100)
        for step in range(40):
            _, _, done, info = env.step(torch.tensor([[[0., 0., 1. if step % 20 < 10 else -1.]]]))
            self.assertFalse(done.item())
        self.assertGreater(env.stationary_time.item(), 5.9)
        self.assertTrue(info["events"]["stagnating"].item())
        env.close()

    def test_timeout_penalizes_unfinished_task_once(self) -> None:
        config = configuration("unused")
        template = build_curriculum_env(config.curriculum[0], 1, 42, "cpu")
        scenarios = template.scenarios
        template.close()
        environments = [
            TensorDroneEnv(scenarios, config=SimulatorConfig(
                max_episode_steps=1, reward=replace(RewardConfig(), unfinished_task=cost)
            ), device="cpu")
            for cost in (0, 100)
        ]
        rewards = []
        for env in environments:
            _, reward, done, info = env.step(torch.zeros(1, 1, 3))
            self.assertTrue(done.item())
            self.assertTrue(info["events"]["failed_terminal"].item())
            rewards.append(reward.item())
            _, reward_after_done, _, _ = env.step(torch.zeros(1, 1, 3))
            self.assertEqual(reward_after_done.item(), 0)
            env.close()
        self.assertAlmostEqual(rewards[0] - rewards[1], 100, places=4)


if __name__ == "__main__":
    unittest.main()
