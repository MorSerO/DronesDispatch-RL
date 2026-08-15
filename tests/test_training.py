from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from dronesim.training.buffer import RolloutBuffer
from dronesim.training.config import (
    CurriculumStage,
    ModelConfig,
    PPOConfig,
    TrainingConfig,
    load_training_config,
)
from dronesim.training.evaluate import evaluate_checkpoint
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer


def tiny_model_config() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        num_layers=1,
        num_heads=4,
        dim_feedforward=64,
        head_hidden_size=16,
    )


class TransformerModelTests(unittest.TestCase):
    def test_documented_model_has_about_twenty_million_parameters(self) -> None:
        model = CloudBrainActorCritic()
        self.assertGreater(model.parameter_count, 20_000_000)
        self.assertLess(model.parameter_count, 21_000_000)

    def test_forward_action_bounds_and_permutation_equivariance(self) -> None:
        torch.manual_seed(3)
        model = CloudBrainActorCritic(tiny_model_config()).eval()
        observation = {
            "map_feat": torch.randn(2, 4, 64, 64),
            "drones": torch.randn(2, 3, 20),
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
    def test_gae_handles_terminal_transition(self) -> None:
        buffer = RolloutBuffer(
            3,
            1,
            1,
            20,
            torch.zeros(1, 4, 64, 64),
            torch.ones(1, 1, dtype=torch.bool),
        )
        for reward, done, value in ((1.0, False, 0.5), (1.0, True, 0.5), (2.0, False, 0.5)):
            buffer.add(
                torch.zeros(1, 1, 20),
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
        buffer = RolloutBuffer(4, 2, 2, 20, maps, mask)
        for _step in range(4):
            observation = {
                "map_feat": maps,
                "drones": torch.randn(2, 2, 20),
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
        config = load_training_config("configs/train_20m.yaml")
        self.assertEqual(config.ppo.total_env_steps, 400_000_000)
        self.assertGreaterEqual(len(config.curriculum), 10)
        drone_counts = [stage.drones for stage in config.curriculum]
        self.assertEqual(drone_counts, sorted(drone_counts))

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
        self.assertEqual(result.stage, "test")
        self.assertEqual(result.episodes, 2)
        self.assertTrue(torch.isfinite(torch.tensor(result.mean_return)))


if __name__ == "__main__":
    unittest.main()
