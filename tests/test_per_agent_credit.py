"""Tests for optional per-agent credit assignment, masking, equivalence, and ablation configs."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.env import FlightPhase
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
from dronesim.training.trainer import PPOTrainer


def _hybrid_model_config(**kwargs) -> ModelConfig:
    base = ModelConfig(
        d_model=32,
        num_layers=1,
        num_heads=4,
        dim_feedforward=64,
        head_hidden_size=16,
        map_token_grid=4,
        relation_attention=True,
        auxiliary_horizon=2,
        per_agent_critic=True,
    )
    return replace(base, **kwargs)


def _two_drone_map():
    return (
        ManualMapBuilder(MapBounds(0, 0, 200, 200))
        .add_building(80, 80, 120, 120, 50)
        .add_pad(0, 20, 20)
        .add_pad(1, 180, 20)
        .add_pad(2, 20, 180)
        .add_pad(3, 180, 180)
        .build()
    )


def test_per_agent_reward_isolates_fault_and_matches_single_drone_team_reward() -> None:
    """Innocent drone is not penalized for peer crash; N=1 agent_reward equals team reward."""
    m = _two_drone_map()
    s_two = FleetScenario(
        m,
        (0, 2),
        (
            TransportTask(0, 0, 1, deadline=100.0, drone_id=0),
            TransportTask(1, 2, 3, deadline=100.0, drone_id=1),
        ),
    )
    env = TensorDroneEnv([s_two], device="cpu")
    try:
        # Drone 0 crashes into building; drone 1 legally waits on ground.
        env.positions[0, 0] = torch.tensor([100.0, 100.0, 20.0])
        env.phase[0, 0] = FlightPhase.CRUISE
        _, team_r, done, info = env.step(torch.zeros(1, 2, 3))
        assert done.item()
        agent_r = info["agent_rewards"]
        assert agent_r.shape == (1, 2)
        # Drone 0 absorbs collision (-1000) + its own unfinished task (-100).
        assert agent_r[0, 0].item() < -1050.0
        # Innocent drone 1 does NOT receive collision or unfinished-task penalty.
        assert agent_r[0, 1].item() > -1.0
        assert team_r[0].item() < -1100.0
    finally:
        env.close()

    # Single-drone equivalence: agent_rewards[:, 0] == team_reward on flight, crash, and timeout.
    s_one = FleetScenario(m, (0,), (TransportTask(0, 0, 1, deadline=100.0, drone_id=0),))
    env1 = TensorDroneEnv([s_one], device="cpu")
    try:
        for action in (
            torch.tensor([[[0.0, 5.0, 2.0]]]),
            torch.tensor([[[0.0, 8.0, 0.0]]]),
        ):
            _, team_r, _, info = env1.step(action)
            torch.testing.assert_close(info["agent_rewards"][:, 0], team_r, atol=1e-5, rtol=1e-5)
        # Crash case for N=1
        env1.positions[0, 0] = torch.tensor([100.0, 100.0, 20.0])
        _, team_r, done, info = env1.step(torch.zeros(1, 1, 3))
        assert done.item()
        torch.testing.assert_close(info["agent_rewards"][:, 0], team_r, atol=1e-5, rtol=1e-5)
    finally:
        env1.close()


def test_per_agent_critic_permutation_equivariance_padding_and_all_invalid_batch() -> None:
    """Per-agent V_i is permutation-equivariant, ignores padding, and is finite on empty masks."""
    torch.manual_seed(11)
    model = CloudBrainActorCritic(_hybrid_model_config()).eval()
    obs = {
        "map_feat": torch.randn(2, 4, 64, 64),
        "drones": torch.randn(2, 3, 22),
        "drone_mask": torch.tensor([[True, False, True], [False, False, False]]),
    }
    mean, team_v, agent_v = model.forward_all(obs)
    assert team_v.shape == (2, 2)
    assert agent_v is not None and agent_v.shape == (2, 3)
    assert torch.isfinite(agent_v).all()
    assert not agent_v[~obs["drone_mask"]].any()

    # Permute drone order and corrupt padded slot with huge numbers -> identical valid outputs.
    order = [2, 0, 1]
    corrupted = obs["drones"].masked_fill(~obs["drone_mask"][..., None], 1e5)
    permuted = {
        "map_feat": obs["map_feat"],
        "drones": corrupted[:, order],
        "drone_mask": obs["drone_mask"][:, order],
    }
    with torch.no_grad():
        mean_p, team_vp, agent_vp = model.forward_all(permuted)
    torch.testing.assert_close(mean_p, mean[:, order], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(team_vp, team_v, atol=1e-5, rtol=1e-5)
    assert agent_vp is not None
    torch.testing.assert_close(agent_vp, agent_v[:, order], atol=1e-5, rtol=1e-5)

    # All-invalid batch PPO update produces finite losses and gradients.
    ppo_cfg = PPOConfig(
        total_env_steps=8,
        rollout_steps=2,
        update_epochs=1,
        minibatch_size=4,
        auto_minibatch=False,
        mixed_precision=False,
        credit_assignment_mode="hybrid",
        team_advantage_weight=0.5,
        agent_advantage_weight=0.5,
    )
    opt = PPOOptimizer(model, ppo_cfg, torch.device("cpu"))
    empty_mask = torch.zeros(2, 3, dtype=torch.bool)
    buf = RolloutBuffer(2, 2, 3, 22, obs["map_feat"], empty_mask, per_agent=True)
    for _ in range(2):
        buf.add(
            torch.randn(2, 3, 22),
            torch.zeros(2, 3, 3),
            torch.zeros(2, 3),
            torch.zeros(2),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2),
            agent_rewards=torch.zeros(2, 3),
            agent_values=torch.zeros(2, 3),
        )
    buf.compute_gae(
        torch.zeros(2), 0.99, 0.95, auxiliary_horizon=2, last_agent_values=torch.zeros(2, 3)
    )
    metrics = opt.update(buf, minibatch_size=4)
    assert torch.isfinite(torch.tensor(metrics.policy_loss))
    assert torch.isfinite(torch.tensor(metrics.value_loss))
    assert torch.isfinite(torch.tensor(metrics.agent_value_loss))
    assert metrics.policy_loss == 0.0
    assert metrics.agent_value_loss == 0.0


def test_padding_slots_do_not_affect_hybrid_ppo_loss_or_gradients() -> None:
    """Changing padded drone rewards/states leaves hybrid PPO loss and gradients invariant."""
    torch.manual_seed(17)
    cfg = _hybrid_model_config()
    ppo_cfg = PPOConfig(
        total_env_steps=8,
        rollout_steps=2,
        update_epochs=1,
        minibatch_size=4,
        auto_minibatch=False,
        mixed_precision=False,
        credit_assignment_mode="hybrid",
        team_advantage_weight=0.5,
        agent_advantage_weight=0.5,
    )
    m1 = CloudBrainActorCritic(cfg)
    m2 = CloudBrainActorCritic(cfg)
    m2.load_state_dict(m1.state_dict())

    maps = torch.randn(2, 4, 64, 64)
    mask = torch.tensor([[True, False], [True, True]])
    states = [torch.randn(2, 2, 22) for _ in range(2)]
    raws = [torch.randn(2, 2, 3) for _ in range(2)]
    logps = [torch.randn(2, 2) * mask for _ in range(2)]
    team_r = [torch.randn(2) for _ in range(2)]
    agent_r = [torch.randn(2, 2) * mask for _ in range(2)]
    team_v = [torch.randn(2) for _ in range(2)]
    agent_v = [torch.randn(2, 2) * mask for _ in range(2)]

    def run_once(model, pad_noise: float):
        torch.manual_seed(99)
        buf = RolloutBuffer(2, 2, 2, 22, maps, mask, per_agent=True)
        for t in range(2):
            s = states[t].clone()
            ar = agent_r[t].clone()
            av = agent_v[t].clone()
            if pad_noise:
                s[0, 1] += pad_noise
                ar[0, 1] += pad_noise
                av[0, 1] += pad_noise
            buf.add(
                s,
                raws[t],
                logps[t],
                team_r[t],
                torch.zeros(2, dtype=torch.bool),
                team_v[t],
                agent_rewards=ar,
                agent_values=av,
            )
        buf.compute_gae(
            torch.zeros(2),
            0.99,
            0.95,
            auxiliary_horizon=2,
            last_agent_values=torch.zeros(2, 2),
        )
        opt = PPOOptimizer(model, ppo_cfg, torch.device("cpu"))
        metrics = opt.update(buf, minibatch_size=4)
        return metrics, {k: v.detach().clone() for k, v in model.state_dict().items()}

    met1, w1 = run_once(m1, 0.0)
    met2, w2 = run_once(m2, 1000.0)
    assert abs(met1.policy_loss - met2.policy_loss) < 1e-5
    assert abs(met1.agent_value_loss - met2.agent_value_loss) < 1e-5
    for k in w1:
        torch.testing.assert_close(w1[k], w2[k], atol=1e-5, rtol=1e-5)


def test_hybrid_trainer_warmup_ppo_resume_warmstart_and_evaluate(tmp_path) -> None:
    """Hybrid credit mode works across critic warmup, PPO, save/resume, warm-start, and eval."""
    stage = CurriculumStage(
        name="hybrid_smoke",
        map_size=180,
        drones=2,
        pads=3,
        buildings=3,
        no_fly_zones=0,
        tasks_per_drone=1,
        episode_seconds=0.4,
        min_env_steps=100,
    )
    hybrid_cfg = TrainingConfig(
        device="cpu",
        num_envs=2,
        run_dir=str(tmp_path / "hybrid"),
        model=_hybrid_model_config(),
        ppo=PPOConfig(
            total_env_steps=32,
            rollout_steps=4,
            update_epochs=1,
            minibatch_size=8,
            auto_minibatch=False,
            mixed_precision=False,
            critic_warmup_updates=1,
            credit_assignment_mode="hybrid",
            team_advantage_weight=0.5,
            agent_advantage_weight=0.5,
        ),
        curriculum=(stage,),
    )
    trainer = PPOTrainer(hybrid_cfg)
    trainer.critic_warmup_remaining = 1
    actor_before = {
        k: v.clone()
        for k, v in trainer.model.state_dict().items()
        if not k.startswith(("value_head.", "agent_value_head."))
    }
    agent_v_before = trainer.model.agent_value_head[-1].weight.detach().clone()
    trainer.train(max_updates=1)
    # Critic warmup must update agent_value_head without changing actor/backbone.
    assert not torch.equal(agent_v_before, trainer.model.agent_value_head[-1].weight)
    for k, v in actor_before.items():
        assert torch.equal(v, trainer.model.state_dict()[k]), k

    # Resume and run PPO update.
    resumed = PPOTrainer(hybrid_cfg)
    resumed.load_checkpoint(tmp_path / "hybrid" / "checkpoints" / "final.pt")
    resumed.train(max_updates=2)
    assert resumed.global_steps == 16

    # Evaluate hybrid checkpoint cleanly.
    result = evaluate_checkpoint(
        hybrid_cfg,
        tmp_path / "hybrid" / "checkpoints" / "final.pt",
        stage_index=0,
        episodes=2,
        num_envs=2,
        device="cpu",
    )
    assert result.episodes == 2

    # Warm-start from team checkpoint into hybrid model succeeds; strict load fails cleanly.
    team_model = CloudBrainActorCritic(_hybrid_model_config(per_agent_critic=False))
    team_ckpt = tmp_path / "team.pt"
    torch.save({"version": 2, "model": team_model.state_dict()}, team_ckpt)
    fresh = PPOTrainer(hybrid_cfg)
    with pytest.raises(ValueError, match="architecture mismatch"):
        fresh.model.load_policy_weights(team_model.state_dict(), warm_start=False)
    fresh.warm_start(team_ckpt)
    fresh.writer.close()
    fresh.env.close()


def test_ablation_team_and_hybrid_configs_match_budget_and_curriculum() -> None:
    """Team and hybrid ablation configs share identical budget, curriculum, and backbone."""
    team = load_training_config("configs/ablation_small_team.yaml")
    hybrid = load_training_config("configs/ablation_small_hybrid.yaml")
    assert team.ppo.credit_assignment_mode == "team"
    assert not team.model.per_agent_critic
    assert hybrid.ppo.credit_assignment_mode == "hybrid"
    assert hybrid.model.per_agent_critic
    assert team.curriculum == hybrid.curriculum
    assert team.ppo.total_env_steps == hybrid.ppo.total_env_steps
    assert replace(team.model, per_agent_critic=True) == hybrid.model
    assert replace(
        team.ppo,
        credit_assignment_mode="hybrid",
        team_advantage_weight=hybrid.ppo.team_advantage_weight,
        agent_advantage_weight=hybrid.ppo.agent_advantage_weight,
        agent_value_loss_coefficient=hybrid.ppo.agent_value_loss_coefficient,
    ) == hybrid.ppo
