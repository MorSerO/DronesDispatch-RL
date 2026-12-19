"""Small and Large share the same policy, auxiliary supervision and C0 teacher gate."""

import argparse
from dataclasses import replace

import pytest
import torch

from dronesim.cli import _config_path, _model_options
from dronesim.training.config import load_training_config
from dronesim.training.model import CloudBrainActorCritic


@pytest.mark.parametrize(
    ("size", "params", "max_fleet", "layers", "width", "heads"),
    [("small", 1_776_028, 4, 3, 128, 4), ("large", 22_652_896, 64, 6, 512, 8)],
)
def test_preset_policy_and_curriculum(size, params, max_fleet, layers, width, heads):
    cfg = load_training_config(f"configs/train_{size}.yaml")
    assert cfg.run_dir == f"artifacts/training/{size}"
    assert cfg.curriculum[-1].drones == max_fleet
    assert cfg.curriculum[0].teacher_env_steps == 1_000_000
    assert cfg.curriculum[0].success_threshold == 0.97
    assert cfg.curriculum[0].teacher == "rule"
    if size == "small":
        # Single-drone obstacle avoidance is demonstrated; multi-drone stages never are.
        assert cfg.curriculum[1].teacher == "planner"
        assert cfg.curriculum[1].teacher_env_steps == 1_000_000
        assert cfg.curriculum[1].drones == 1
    assert all(s.teacher_env_steps == 0 for s in cfg.curriculum if s.drones > 1)
    assert all(s.min_deadline_fraction == 0.5 for s in cfg.curriculum[2:])
    assert cfg.ppo.critic_warmup_updates == 8
    assert cfg.ppo.transition_imitation_coefficient > 0
    assert cfg.ppo.auxiliary_coefficient > 0
    assert cfg.ppo.gae_lambda == 0.997
    assert cfg.model.auxiliary_horizon == 50
    assert (cfg.model.num_layers, cfg.model.d_model, cfg.model.num_heads) == (layers, width, heads)
    model = CloudBrainActorCritic() if size == "large" else CloudBrainActorCritic(cfg.model)
    assert model.parameter_count == params
    assert model.config.d_model == cfg.model.d_model
    assert cfg.model.map_token_grid == model.map_encoder.grid == 8
    assert cfg.model.relation_attention
    assert model.fleet_attention.heads == model.cross_attention.num_heads == heads
    obs = {
        "map_feat": torch.randn(1, 4, 64, 64),
        "drones": torch.randn(1, max_fleet, 22),
        "drone_mask": torch.ones(1, max_fleet, dtype=torch.bool),
    }
    with torch.no_grad():
        mean, values = model.eval().forward_values(obs)
    assert mean.shape == (1, max_fleet, 3)
    assert values.shape == (1, 2)
    assert torch.isfinite(values).all() and torch.isfinite(mean).all()


def test_cli_presets_and_legacy_config_are_unambiguous():
    parser = argparse.ArgumentParser()
    _model_options(parser)
    assert _config_path(parser.parse_args([])).name == "train_large.yaml"
    assert _config_path(parser.parse_args(["--size", "Small"])).name == "train_small.yaml"
    assert _config_path(parser.parse_args(["--config", "custom.yaml"])).name == "custom.yaml"
    with pytest.raises(SystemExit):
        parser.parse_args(["--size", "large", "--config", "custom.yaml"])


def test_legacy_warm_start_preserves_new_modules_and_mismatches_fail_before_loading():
    small = load_training_config("configs/train_small.yaml").model
    old = replace(small, map_token_grid=1, relation_attention=False, auxiliary_horizon=0)
    source = CloudBrainActorCritic(old)
    model = CloudBrainActorCritic(small)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    with pytest.raises(ValueError, match="architecture mismatch"):
        model.load_policy_weights(source.state_dict())
    model.load_policy_weights(source.state_dict(), warm_start=True)
    for name, tensor in model.state_dict().items():
        if name in source.state_dict() and not name.startswith("value_head.") and name != "log_std":
            assert torch.equal(source.state_dict()[name], tensor)
        else:
            assert torch.equal(before[name], tensor)
    wrong = CloudBrainActorCritic(replace(small, d_model=64)).state_dict()
    for warm in (True, False):
        with pytest.raises(ValueError, match="cannot be interchanged"):
            model.load_policy_weights(wrong, warm_start=warm)


def test_presets_differ_only_in_network_capacity_and_keep_small_compatibility():
    small = load_training_config("configs/train_small.yaml")
    large = load_training_config("configs/train_large.yaml")
    research = load_training_config("configs/train_research.yaml")
    assert replace(small, run_dir=research.run_dir) == research
    assert replace(
        small.model,
        d_model=512,
        num_heads=8,
        num_layers=6,
        dim_feedforward=2048,
        head_hidden_size=256,
    ) == large.model
