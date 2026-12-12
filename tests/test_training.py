from __future__ import annotations

import json
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import (
    FleetScenario,
    RuleBasedController,
    TransportTask,
    run_baseline,
    save_scenario,
)
from dronesim.training.buffer import RolloutBuffer, TeacherBuffer
from dronesim.training.config import (
    CurriculumStage,
    ModelConfig,
    PPOConfig,
    TrainingConfig,
    load_training_config,
)
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.evaluate import evaluate_checkpoint
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer
from dronesim.training.trainer import PPOTrainer


def tiny_model_config() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        num_layers=1,
        num_heads=4,
        dim_feedforward=64,
        head_hidden_size=16,
    )


class TransformerModelTests(unittest.TestCase):
    def test_legacy_model_has_about_twenty_million_parameters(self) -> None:
        legacy = load_training_config("configs/train_20m.yaml")
        model = CloudBrainActorCritic(legacy.model)
        self.assertGreater(model.parameter_count, 20_000_000)
        self.assertLess(model.parameter_count, 21_000_000)

    def test_forward_action_bounds_and_permutation_equivariance(self) -> None:
        torch.manual_seed(3)
        model = CloudBrainActorCritic(tiny_model_config()).eval()
        observation = {
            "map_feat": torch.randn(2, 4, 64, 64),
            "drones": torch.randn(2, 3, 22),
            "drone_mask": torch.tensor([[True, True, False], [True, True, True]]),
        }
        mean, value = model(observation)
        raw = torch.zeros_like(mean)
        action = model.decode_actions(raw, observation["drone_mask"])
        self.assertEqual(tuple(mean.shape), (2, 3, 3))
        self.assertEqual(tuple(value.shape), (2,))
        self.assertTrue((action[..., 1] >= 0).all())
        self.assertTrue((action[..., 1] <= 20).all())
        self.assertTrue((action[..., 2].abs() <= 5).all())

        permutation = torch.tensor([1, 0, 2])
        permuted = {
            "map_feat": observation["map_feat"],
            "drones": observation["drones"][:, permutation],
            "drone_mask": observation["drone_mask"][:, permutation],
        }
        permuted_mean, permuted_value = model(permuted)
        self.assertTrue(torch.allclose(permuted_mean, mean[:, permutation], atol=1e-5))
        self.assertTrue(torch.allclose(permuted_value, value, atol=1e-5))


class PPOTests(unittest.TestCase):
    def test_teacher_imitation_reduces_action_error(self) -> None:
        torch.manual_seed(7)
        model = CloudBrainActorCritic(tiny_model_config())
        optimizer = PPOOptimizer(
            model,
            PPOConfig(
                total_env_steps=32,
                rollout_steps=4,
                learning_rate=3e-4,
                minibatch_size=4,
                auto_minibatch=False,
                mixed_precision=False,
            ),
            torch.device("cpu"),
        )
        maps = torch.zeros(4, 4, 64, 64)
        mask = torch.ones(4, 1, dtype=torch.bool)
        buffer = TeacherBuffer(4, 4, 1, 22, maps, mask)
        states = torch.zeros(4, 1, 22)
        teacher_actions = torch.tensor([[[0.5, 4.0, 2.0]]] * 4)
        for _step in range(4):
            buffer.add(states, teacher_actions)
        observation = {"map_feat": maps, "drones": states, "drone_mask": mask}
        with torch.no_grad():
            mean, _value = model(observation)
            before = (model.decode_actions(mean, mask) - teacher_actions).square().mean()
        loss = optimizer.imitate(buffer, minibatch_size=4, epochs=4)
        with torch.no_grad():
            mean, _value = model(observation)
            after = (model.decode_actions(mean, mask) - teacher_actions).square().mean()
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertLess(after.item(), before.item())

    def test_c0_teacher_completes_random_point_to_point_routes(self) -> None:
        stage = load_training_config("configs/train_large.yaml").curriculum[0]
        env = build_curriculum_env(stage, 4, seed=42, device="cpu")
        try:
            metrics = run_baseline(env, RuleBasedController())
            self.assertTrue((metrics["success_rate"] == 1.0).all().item())
            self.assertTrue((metrics["collision_count"] == 0).all().item())
        finally:
            env.close()

    def test_gae_handles_terminal_transition(self) -> None:
        buffer = RolloutBuffer(
            3,
            1,
            1,
            22,
            torch.zeros(1, 4, 64, 64),
            torch.ones(1, 1, dtype=torch.bool),
        )
        for reward, done, value in ((1.0, False, 0.5), (1.0, True, 0.5), (2.0, False, 0.5)):
            buffer.add(
                torch.zeros(1, 1, 22),
                torch.zeros(1, 1, 3),
                torch.zeros(1, 1),
                torch.tensor([reward]),
                torch.tensor([done]),
                torch.tensor([value]),
            )
        buffer.compute_gae(torch.tensor([0.5]), gamma=1.0, gae_lambda=1.0)
        self.assertTrue(torch.allclose(buffer.returns[:, 0], torch.tensor([2.0, 1.0, 2.5])))

    def test_tiny_ppo_update_is_finite(self) -> None:
        torch.manual_seed(4)
        model = CloudBrainActorCritic(tiny_model_config())
        ppo_config = PPOConfig(
            total_env_steps=8,
            rollout_steps=4,
            update_epochs=1,
            minibatch_size=4,
            auto_minibatch=False,
            mixed_precision=False,
        )
        optimizer = PPOOptimizer(model, ppo_config, torch.device("cpu"))
        maps = torch.randn(2, 4, 64, 64)
        mask = torch.tensor([[True, True], [True, False]])
        buffer = RolloutBuffer(4, 2, 2, 22, maps, mask)
        for _step in range(4):
            observation = {
                "map_feat": maps,
                "drones": torch.randn(2, 2, 22),
                "drone_mask": mask,
            }
            with torch.no_grad():
                _, raw, log_probability, value = model.act(observation)
            buffer.add(
                observation["drones"],
                raw,
                log_probability,
                torch.randn(2),
                torch.zeros(2, dtype=torch.bool),
                value,
            )
        buffer.compute_gae(torch.zeros(2), gamma=0.99, gae_lambda=0.95)
        metrics = optimizer.update(buffer, minibatch_size=4)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.policy_loss)))
        self.assertTrue(torch.isfinite(torch.tensor(metrics.value_loss)))

    def test_default_training_config_has_gradual_curriculum(self) -> None:
        config = load_training_config("configs/train_large.yaml")
        self.assertEqual(config.ppo.total_env_steps, 400_000_000)
        self.assertEqual(config.map_refresh_interval_steps, 2_000_000)
        self.assertGreaterEqual(len(config.curriculum), 10)
        drone_counts = [stage.drones for stage in config.curriculum]
        self.assertEqual(drone_counts, sorted(drone_counts))
        self.assertTrue(all(stage.promotion_hold_steps > 0 for stage in config.curriculum))
        self.assertTrue(all(stage.max_env_steps == 0 for stage in config.curriculum))
        self.assertEqual(config.curriculum[0].teacher_env_steps, 1_000_000)
        self.assertTrue(all(stage.teacher_env_steps == 0 for stage in config.curriculum[1:]))

    def test_teacher_phase_switches_to_autonomous_ppo_after_resume(self) -> None:
        stage = CurriculumStage(
            name="teacher_smoke",
            map_size=120,
            drones=1,
            pads=2,
            buildings=0,
            no_fly_zones=0,
            tasks_per_drone=1,
            episode_seconds=0.1,
            teacher_env_steps=2,
            teacher_eval_interval_steps=1,
            min_env_steps=10,
        )
        with TemporaryDirectory() as directory, patch.object(
            PPOTrainer, "_evaluate_student",
            return_value={
                f"student_{split}_{mode}_success": 1.0
                for split in ("train", "heldout") for mode in ("deterministic", "sampled")
            },
        ):
            config = TrainingConfig(
                device="cpu",
                num_envs=1,
                run_dir=directory,
                model=tiny_model_config(),
                ppo=PPOConfig(
                    total_env_steps=4,
                    rollout_steps=1,
                    update_epochs=1,
                    minibatch_size=1,
                    auto_minibatch=False,
                    mixed_precision=False,
                    critic_warmup_updates=0,
                ),
                curriculum=(stage,),
            )
            trainer = PPOTrainer(config)
            trainer.train(max_updates=2, save_final_checkpoint=False)
            teacher_checkpoint = Path(directory) / "checkpoints" / "teacher-final.pt"
            self.assertTrue(teacher_checkpoint.exists())

            resumed = PPOTrainer(config)
            resumed.load_checkpoint(teacher_checkpoint)
            self.assertFalse(resumed._using_teacher())
            self.assertEqual(len(resumed.recent_success), 0)
            resumed.train(max_updates=4, save_final_checkpoint=False)
            rows = [
                json.loads(line)
                for line in (Path(directory) / "metrics.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual([row["phase"] for row in rows], ["teacher", "teacher", "ppo", "ppo"])
            self.assertTrue(all(row["teacher_loss"] is not None for row in rows[:2]))
            self.assertTrue(all(row["teacher_loss"] is None for row in rows[2:]))
            self.assertTrue(all(row["policy_loss"] is None for row in rows[:2]))
            self.assertTrue(all(row["policy_loss"] is not None for row in rows[2:]))

    def test_curriculum_requires_sustained_quality_and_resets_on_drop(self) -> None:
        stage = CurriculumStage(
            name="qualification",
            map_size=120,
            drones=1,
            pads=2,
            buildings=0,
            no_fly_zones=0,
            tasks_per_drone=1,
            success_threshold=0.9,
            min_env_steps=0,
            promotion_hold_steps=4,
            max_env_steps=0,
        )
        final_stage = CurriculumStage(
            name="final",
            map_size=120,
            drones=1,
            pads=2,
            buildings=0,
            no_fly_zones=0,
            tasks_per_drone=1,
        )
        trainer = object.__new__(PPOTrainer)
        trainer.config = TrainingConfig(num_envs=2, curriculum=(stage, final_stage))
        trainer.stage_index = 0
        trainer.stage_steps = 2
        trainer.ppo_stage_steps = 2
        trainer.promotion_qualification_steps = 0
        trainer.recent_success = deque((0.95, 0.95), maxlen=200)

        self.assertIsNone(trainer._assess_curriculum(batch_steps=2))
        self.assertEqual(trainer.promotion_qualification_steps, 2)
        trainer.recent_success = deque((0.95, 0.50), maxlen=200)
        self.assertIsNone(trainer._assess_curriculum(batch_steps=2))
        self.assertEqual(trainer.promotion_qualification_steps, 0)
        trainer.recent_success = deque((0.95, 0.95), maxlen=200)
        self.assertIsNone(trainer._assess_curriculum(batch_steps=2))
        self.assertEqual(trainer._assess_curriculum(batch_steps=2), "sustained_quality")

    def test_curriculum_maps_are_seeded_random_and_reproducible(self) -> None:
        stage = load_training_config("configs/train_large.yaml").curriculum[1]
        first = build_curriculum_env(stage, 1, seed=100, device="cpu")
        repeated = build_curriculum_env(stage, 1, seed=100, device="cpu")
        different = build_curriculum_env(stage, 1, seed=101, device="cpu")
        try:
            self.assertEqual(first.scenarios[0].map_data, repeated.scenarios[0].map_data)
            self.assertNotEqual(first.scenarios[0].map_data, different.scenarios[0].map_data)
        finally:
            first.close()
            repeated.close()
            different.close()

    def test_checkpoint_evaluation_uses_held_out_environment(self) -> None:
        model_config = tiny_model_config()
        model = CloudBrainActorCritic(model_config)
        stage = CurriculumStage(
            name="test",
            map_size=120,
            drones=1,
            pads=2,
            buildings=0,
            no_fly_zones=0,
            tasks_per_drone=1,
            episode_seconds=0.1,
            min_env_steps=1,
            max_env_steps=2,
        )
        config = TrainingConfig(
            device="cpu",
            num_envs=2,
            model=model_config,
            ppo=PPOConfig(
                total_env_steps=2,
                rollout_steps=1,
                update_epochs=1,
                minibatch_size=2,
                mixed_precision=False,
            ),
            curriculum=(stage,),
        )
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pt"
            torch.save({"model": model.state_dict(), "stage_index": 0}, checkpoint)
            result = evaluate_checkpoint(config, checkpoint, episodes=2, num_envs=2, device="cpu")
            map_data = (
                ManualMapBuilder(MapBounds(0, 0, 120, 120))
                .add_pad(0, 10, 10)
                .add_pad(1, 110, 110)
                .build()
            )
            scenario_path = save_scenario(
                FleetScenario(
                    map_data,
                    (0,),
                    (TransportTask(0, 0, 1, deadline=20.0, drone_id=0),),
                ),
                Path(directory) / "custom.scenario.json",
            )
            custom_result = evaluate_checkpoint(
                config,
                checkpoint,
                episodes=2,
                num_envs=2,
                device="cpu",
                scenario_path=scenario_path,
                episode_seconds=0.1,
            )
        self.assertEqual(result.stage, "test")
        self.assertEqual(result.episodes, 2)
        self.assertTrue(torch.isfinite(torch.tensor(result.mean_return)))
        self.assertTrue(custom_result.stage.startswith("custom:"))


if __name__ == "__main__":
    unittest.main()
