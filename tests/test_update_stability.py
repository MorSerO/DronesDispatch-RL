"""KL-adaptive learning rate, critic-to-backbone gradient scaling and CUDA resume."""

from dataclasses import replace

import pytest
import torch

from dronesim.training.config import ModelConfig, PPOConfig, load_training_config
from dronesim.training.model import CloudBrainActorCritic, _scale_gradient
from dronesim.training.ppo import PPOOptimizer


def _observation(batch: int = 2, drones: int = 3) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "map_feat": torch.randn(batch, 4, 64, 64),
        "drones": torch.randn(batch, drones, 22),
        "drone_mask": torch.ones(batch, drones, dtype=torch.bool),
    }


def test_scale_gradient_is_identity_forward_and_scales_backward():
    x = torch.randn(4, requires_grad=True)
    for scale in (1.0, 0.25, 0.0):
        x.grad = None
        y = _scale_gradient(x, scale)
        assert torch.equal(y, x)
        # Add a unit-gradient path so backward also works when the scaled branch is detached.
        (y.sum() + x.sum()).backward()
        assert torch.allclose(x.grad, torch.full_like(x, 1.0 + scale))


def _backbone_value_grad(scale: float) -> torch.Tensor:
    torch.manual_seed(1)
    model = CloudBrainActorCritic(ModelConfig(d_model=32, num_layers=1, num_heads=4,
                                              dim_feedforward=64, head_hidden_size=32))
    _, values, _, _ = model.forward_extended(_observation(), value_gradient_scale=scale)
    values[:, 0].sum().backward()
    grad = model.drone_encoder[0].weight.grad
    return torch.zeros_like(model.drone_encoder[0].weight) if grad is None else grad


def test_value_gradient_scale_limits_backbone_updates():
    full = _backbone_value_grad(1.0)
    tenth = _backbone_value_grad(0.1)
    none = _backbone_value_grad(0.0)
    assert full.abs().sum() > 0
    assert torch.allclose(tenth, 0.1 * full, atol=1e-6, rtol=1e-4)
    assert torch.count_nonzero(none) == 0


def test_adaptive_learning_rate_shrinks_grows_and_clamps():
    config = PPOConfig(
        adaptive_kl_learning_rate=True, adaptive_lr_initial_scale=0.1,
        adaptive_lr_min_scale=0.01, adaptive_lr_max_scale=1.0, adaptive_lr_factor=2.0,
        target_kl=0.02, anneal_learning_rate=False, mixed_precision=False,
    )
    model = CloudBrainActorCritic(ModelConfig(d_model=32, num_layers=1, num_heads=4,
                                              dim_feedforward=64, head_hidden_size=32))
    ppo = PPOOptimizer(model, config, torch.device("cpu"))
    assert ppo.learning_rate_scale == pytest.approx(0.1)
    ppo._adapt_learning_rate(0.05)  # > 2 * target
    assert ppo.learning_rate_scale == pytest.approx(0.05)
    ppo._adapt_learning_rate(0.02)  # inside the band: unchanged
    assert ppo.learning_rate_scale == pytest.approx(0.05)
    ppo._adapt_learning_rate(0.001, stopped_early=True)  # cut short: shrink despite low KL
    assert ppo.learning_rate_scale == pytest.approx(0.025)
    ppo._adapt_learning_rate(0.001)
    assert ppo.learning_rate_scale == pytest.approx(0.05)
    ppo._adapt_learning_rate(0.001)  # < target / 2
    assert ppo.learning_rate_scale == pytest.approx(0.1)
    for _ in range(20):
        ppo._adapt_learning_rate(10.0)
    assert ppo.learning_rate_scale == pytest.approx(0.01)
    for _ in range(20):
        ppo._adapt_learning_rate(0.0)
    assert ppo.learning_rate_scale == pytest.approx(1.0)

    ppo.learning_rate_scale = 0.2
    assert ppo.set_progress(0, adaptive=True) == pytest.approx(config.learning_rate * 0.2)
    assert ppo.set_progress(0, adaptive=False) == pytest.approx(config.learning_rate)

    restored = PPOOptimizer(model, config, torch.device("cpu"))
    restored.load_state_dict(ppo.state_dict())
    assert restored.learning_rate_scale == pytest.approx(0.2)


def test_adaptive_learning_rate_is_off_by_default():
    config = PPOConfig(mixed_precision=False)
    model = CloudBrainActorCritic(ModelConfig(d_model=32, num_layers=1, num_heads=4,
                                              dim_feedforward=64, head_hidden_size=32))
    ppo = PPOOptimizer(model, config, torch.device("cpu"))
    ppo._adapt_learning_rate(100.0)
    assert ppo.learning_rate_scale == 1.0
    assert config.critic_backbone_gradient_scale == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_lr_factor": 1.0},
        {"adaptive_lr_initial_scale": 2.0},
        {"adaptive_lr_min_scale": 0.0},
        {"critic_backbone_gradient_scale": 1.5},
        {"kl_early_stop_multiplier": 0.5},
    ],
)
def test_invalid_stability_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PPOConfig(**kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA resume path")
def test_cuda_checkpoint_resumes(tmp_path):
    from dronesim.training.trainer import PPOTrainer

    base = load_training_config("configs/train_small.yaml")
    config = replace(
        base, device="cuda:0", num_envs=2, run_dir=str(tmp_path / "run"),
        ppo=replace(base.ppo, rollout_steps=64, total_env_steps=128),
    )
    trainer = PPOTrainer(config)
    path = trainer.save_checkpoint(tmp_path / "ck.pt")
    trainer.writer.close()
    trainer.env.close()
    resumed = PPOTrainer(config)
    resumed.load_checkpoint(path)  # used to fail: CUDA RNG state loaded onto the GPU
    assert resumed.ppo.learning_rate_scale == pytest.approx(0.1)
    resumed.writer.close()
    resumed.env.close()


def test_adaptive_scale_applies_to_actor_group_only():
    config = PPOConfig(
        adaptive_kl_learning_rate=True, adaptive_lr_initial_scale=0.01,
        adaptive_lr_min_scale=0.001, anneal_learning_rate=False, mixed_precision=False,
    )
    model = CloudBrainActorCritic(ModelConfig(d_model=32, num_layers=1, num_heads=4,
                                              dim_feedforward=64, head_hidden_size=32))
    ppo = PPOOptimizer(model, config, torch.device("cpu"))
    groups = {group["role"]: group for group in ppo.optimizer.param_groups}
    critic_ids = {id(p) for p in model.critic_parameters()}
    assert {id(p) for p in groups["critic"]["params"]} == critic_ids
    assert id(model.log_std) in {id(p) for p in groups["actor"]["params"]}
    returned = ppo.set_progress(0)
    assert returned == pytest.approx(config.learning_rate * 0.01)
    assert groups["actor"]["lr"] == pytest.approx(config.learning_rate * 0.01)
    assert groups["critic"]["lr"] == pytest.approx(config.learning_rate)


def test_single_group_checkpoint_loads_into_split_optimizer():
    model = CloudBrainActorCritic(ModelConfig(d_model=32, num_layers=1, num_heads=4,
                                              dim_feedforward=64, head_hidden_size=32))
    legacy = PPOOptimizer(model, PPOConfig(mixed_precision=False), torch.device("cpu"))
    split = PPOOptimizer(
        model, PPOConfig(adaptive_kl_learning_rate=True, mixed_precision=False),
        torch.device("cpu"),
    )
    split.load_state_dict(legacy.state_dict())  # warns and restarts Adam moments
    assert len(split.optimizer.param_groups) == 2
