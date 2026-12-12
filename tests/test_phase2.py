"""Phase 2 tests: local raw-geometry obs, no-grad CNN cache, perturbations, constrained PPO."""

from __future__ import annotations

import math

import torch

from dronesim.maps import Building, MapBounds, MapData, NoFlyZone, Pad
from dronesim.sim import (
    FleetScenario,
    PerturbationConfig,
    RewardConfig,
    SimulatorConfig,
    TensorDroneEnv,
    TransportTask,
)
from dronesim.sim.config import DynamicsConfig
from dronesim.sim.env import FlightPhase
from dronesim.training.buffer import RolloutBuffer
from dronesim.training.config import CurriculumStage, ModelConfig, PPOConfig, TrainingConfig
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import PPOOptimizer
from dronesim.training.trainer import PPOTrainer


def _thin_building_scenario() -> FleetScenario:
    # Narrow 3m building on a 1000m map (much narrower than a 15.6m cell of a 64x64 global raster).
    map_data = MapData(
        name="local-obs-test",
        bounds=MapBounds(0.0, 0.0, 1000.0, 1000.0),
        pads=(
            Pad(0, 200.0, 200.0, 0.0, 0.0),
            Pad(1, 400.0, 200.0, 0.0, 0.0),
        ),
        buildings=(Building(208.5, 195.0, 211.5, 205.0, 50.0),),
        no_fly_zones=(
            NoFlyZone(((180.0, 195.0), (190.0, 195.0), (190.0, 205.0), (180.0, 205.0))),
        ),
    )
    return FleetScenario(
        name="local-obs-test",
        map_data=map_data,
        drone_pad_ids=(0,),
        tasks=(TransportTask(0, 0, 1, deadline=200.0, drone_id=0, generation_time=0.0),),
    )


def test_local_obs_samples_raw_geometry_and_trains_end_to_end(tmp_path) -> None:
    scenario = _thin_building_scenario()
    sim_cfg = SimulatorConfig(local_obs_grid_size=21, local_obs_radius_m=20.0)
    env = TensorDroneEnv([scenario], config=sim_cfg, device="cpu", max_drones=2)
    obs, _ = env.reset(7)
    assert "local_map" in obs
    local = obs["local_map"]
    assert tuple(local.shape) == (1, 2, 4, 21, 21)

    # With radius=20 and grid=21, step=2m. Offset dx=+10m (index 15), dy=0m (index 10) hits x=210
    # inside the 3m wide building [208.5, 211.5] x [195, 205].
    assert float(local[0, 0, 0, 10, 15]) == 1.0
    assert math.isclose(float(local[0, 0, 1, 10, 15]), 50.0 / 100.0, abs_tol=1e-5)
    # Offset dx=-14m (index 3), dy=0m (index 10) hits x=186 inside NFZ [180, 190] x [195, 205].
    assert float(local[0, 0, 2, 10, 3]) == 1.0
    # Padded drone slot (index 1) must remain strictly zero.
    assert float(local[0, 1].abs().sum()) == 0.0

    # End-to-end model + warm-start compatibility + trainer short update.
    base_model = CloudBrainActorCritic(
        ModelConfig(
            d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
            map_token_grid=4, relation_attention=True,
        )
    )
    local_cfg = ModelConfig(
        d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=True,
        local_obs_grid_size=21, local_obs_radius_m=20.0,
    )
    local_model = CloudBrainActorCritic(local_cfg)
    local_model.load_policy_weights(base_model.state_dict(), warm_start=True)
    mean, value = local_model(obs)
    assert mean.isfinite().all() and value.isfinite().all()
    loss = mean.square().sum() + value.square().sum()
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in local_model.local_map_encoder.parameters()
    )

    stage = CurriculumStage(
        name="local-s0", map_size=200.0, drones=2, pads=4, buildings=4, no_fly_zones=1,
        tasks_per_drone=1, episode_seconds=10.0,
    )
    train_cfg = TrainingConfig(
        seed=11, device="cpu", num_envs=2, run_dir=str(tmp_path / "local-run"),
        model=ModelConfig(
            d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
            map_token_grid=4, relation_attention=True,
            local_obs_grid_size=9, local_obs_radius_m=25.0,
        ),
        ppo=PPOConfig(
            total_env_steps=64, rollout_steps=8, update_epochs=1, minibatch_size=8,
            mixed_precision=False,
        ),
        curriculum=(stage,),
    )
    trainer = PPOTrainer(train_cfg)
    trainer.train(max_updates=1, save_final_checkpoint=True)
    ckpt = torch.load(trainer.checkpoint_dir / "final.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_features"]["local_obs_grid_size"] == 9


def test_map_cnn_cache_consistency_invalidation_and_training_gradients() -> None:
    torch.manual_seed(3)
    cfg_cached = ModelConfig(
        d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=True, cache_map_features=True,
    )
    cfg_plain = ModelConfig(
        d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=True, cache_map_features=False,
    )
    cached = CloudBrainActorCritic(cfg_cached).eval()
    plain = CloudBrainActorCritic(cfg_plain).eval()
    plain.load_state_dict(cached.state_dict())

    map_feat = torch.randn(2, 4, 64, 64)
    obs = {
        "map_feat": map_feat,
        "drones": torch.randn(2, 3, 22),
        "drone_mask": torch.ones((2, 3), dtype=torch.bool),
    }

    with torch.no_grad():
        m1, v1 = cached(obs)
        m2, v2 = cached(obs)
        mp, vp = plain(obs)
    assert cached.map_cache_misses == 1
    assert cached.map_cache_hits == 1
    assert torch.allclose(m1, mp, atol=1e-6)
    assert torch.allclose(m2, mp, atol=1e-6)
    assert torch.allclose(v2, vp, atol=1e-6)

    # In-place map mutation must invalidate automatically via tensor._version.
    map_feat.add_(0.25)
    with torch.no_grad():
        m3, _ = cached(obs)
        mp3, _ = plain(obs)
    assert cached.map_cache_misses == 2
    assert torch.allclose(m3, mp3, atol=1e-6)

    # Parameter mutation must invalidate automatically via param._version.
    with torch.no_grad():
        next(cached.map_encoder.parameters()).add_(0.05)
        next(plain.map_encoder.parameters()).add_(0.05)
        m4, _ = cached(obs)
        mp4, _ = plain(obs)
    assert cached.map_cache_misses == 3
    assert torch.allclose(m4, mp4, atol=1e-6)

    # With grad enabled, cache must be bypassed and gradients must match plain model exactly.
    cached.zero_grad()
    plain.zero_grad()
    mc, vc = cached(obs)
    mp_g, vp_g = plain(obs)
    (mc.square().sum() + vc.square().sum()).backward()
    (mp_g.square().sum() + vp_g.square().sum()).backward()
    for p_c in cached.map_encoder.parameters():
        assert p_c.grad is not None and p_c.grad.abs().sum() > 0
    for p_c, p_p in zip(cached.parameters(), plain.parameters(), strict=True):
        assert (p_c.grad is None) == (p_p.grad is None)
        if p_c.grad is not None and p_p.grad is not None:
            assert torch.allclose(p_c.grad, p_p.grad, atol=1e-5)


def test_seeded_wind_dynamics_and_observation_only_noise() -> None:
    map_data = MapData(
        name="perturb-test",
        bounds=MapBounds(0.0, 0.0, 300.0, 300.0),
        pads=(Pad(0, 100.0, 100.0, 0.0, 0.0), Pad(1, 250.0, 100.0, 0.0, 0.0)),
        buildings=(),
        no_fly_zones=(),
    )
    scenario = FleetScenario(
        name="perturb-test",
        map_data=map_data,
        drone_pad_ids=(0,),
        tasks=(TransportTask(0, 0, 1, deadline=200.0, drone_id=0, generation_time=0.0),),
    )

    # Observation-only noise must NOT mutate physical ground truth positions/velocities.
    obs_noise_cfg = SimulatorConfig(
        perturbation=PerturbationConfig(
            enabled=True,
            seed=123,
            position_noise_std_m=2.0,
            velocity_noise_std_mps=0.5,
        )
    )
    env_noisy = TensorDroneEnv([scenario], config=obs_noise_cfg, device="cpu")
    env_clean = TensorDroneEnv([scenario], config=SimulatorConfig(), device="cpu")
    obs_n0, _ = env_noisy.reset(10)
    obs_n0_repeat = env_noisy.observe()
    obs_c0, _ = env_clean.reset(10)

    # Repeated observe() without stepping is deterministic.
    assert torch.equal(obs_n0["drones"], obs_n0_repeat["drones"])
    # Observed state differs from clean, while physical ground truth is identical.
    assert not torch.allclose(obs_n0["drones"][..., :3], obs_c0["drones"][..., :3])
    assert torch.equal(env_noisy.positions, env_clean.positions)
    assert torch.equal(env_noisy.velocities, env_clean.velocities)

    # Wind + dynamics scaling: deterministic under same seed, physically affects trajectory.
    wind_cfg = SimulatorConfig(
        dynamics=DynamicsConfig(dt=0.1),
        perturbation=PerturbationConfig(
            enabled=True,
            seed=42,
            wind_mean_xy=(0.0, 5.0),
            wind_gust_std=1.0,
            dynamics_scale_range=(0.7, 0.8),
        ),
    )
    env_w1 = TensorDroneEnv([scenario], config=wind_cfg, device="cpu")
    env_w2 = TensorDroneEnv([scenario], config=wind_cfg, device="cpu")
    env_w1.reset(5)
    env_w2.reset(5)
    for e in (env_w1, env_w2):
        e.phase.fill_(FlightPhase.CRUISE)
        e.positions[0, 0, 2] = 20.0
    action = torch.tensor([[[0.0, 10.0, 0.0]]])
    for _ in range(5):
        env_w1.step(action)
        env_w2.step(action)
    assert torch.allclose(env_w1.positions, env_w2.positions)
    # Positive +Y wind must displace the airborne drone north (y > 100.0).
    assert float(env_w1.positions[0, 0, 1]) > 101.0
    assert 0.7 <= float(env_w1.dynamics_scale[0, 0]) <= 0.8


def test_constrained_lagrangian_ppo_updates_multiplier_and_trains(tmp_path) -> None:
    torch.manual_seed(9)
    model_cfg = ModelConfig(
        d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32,
        map_token_grid=4, relation_attention=True, cost_critic=True,
    )
    ppo_cfg = PPOConfig(
        total_env_steps=64, rollout_steps=4, update_epochs=1, minibatch_size=4,
        mixed_precision=False,
        cost_constraint_enabled=True,
        cost_limit=0.2,
        lagrange_multiplier_init=0.5,
        lagrange_learning_rate=0.2,
        lagrange_multiplier_max=5.0,
    )
    model = CloudBrainActorCritic(model_cfg)
    ppo = PPOOptimizer(model, ppo_cfg, torch.device("cpu"))

    map_feat = torch.zeros(2, 4, 64, 64)
    drone_mask = torch.ones((2, 2), dtype=torch.bool)
    buf = RolloutBuffer(4, 2, 2, 22, map_feat, drone_mask, track_cost=True)

    for _ in range(4):
        obs = {"map_feat": map_feat, "drones": torch.randn(2, 2, 22), "drone_mask": drone_mask}
        _, raw, logp, val, _, cval = model.act_extended(obs)
        buf.add(
            obs["drones"],
            raw,
            logp,
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
            val,
            costs=torch.full((2,), 0.5),  # total rollout cost 2.0 > limit 0.2
            cost_values=cval,
        )
    buf.compute_gae(torch.zeros(2), 0.99, 0.95, last_cost_value=torch.zeros(2))
    m_high = ppo.update(buf, minibatch_size=4)
    assert math.isfinite(m_high.policy_loss) and math.isfinite(m_high.cost_value_loss)
    assert m_high.lagrange_multiplier > 0.5

    # Low observed cost below limit must decrease Lagrange multiplier.
    buf.clear()
    for _ in range(4):
        obs = {"map_feat": map_feat, "drones": torch.randn(2, 2, 22), "drone_mask": drone_mask}
        _, raw, logp, val, _, cval = model.act_extended(obs)
        buf.add(
            obs["drones"], raw, logp, torch.ones(2), torch.zeros(2, dtype=torch.bool), val,
            costs=torch.zeros(2), cost_values=cval,
        )
    buf.compute_gae(torch.zeros(2), 0.99, 0.95, last_cost_value=torch.zeros(2))
    prev_lam = ppo.lagrange_multiplier
    m_low = ppo.update(buf, minibatch_size=4, observed_episode_cost=0.0)
    assert m_low.lagrange_multiplier < prev_lam

    # State dict roundtrip preserves lagrange_multiplier.
    saved = ppo.state_dict()
    ppo2 = PPOOptimizer(CloudBrainActorCritic(model_cfg), ppo_cfg, torch.device("cpu"))
    ppo2.load_state_dict(saved)
    assert math.isclose(ppo2.lagrange_multiplier, ppo.lagrange_multiplier, abs_tol=1e-7)

    # Full trainer loop with constrained PPO + RewardConfig works cleanly.
    stage = CurriculumStage(
        name="lag-s0", map_size=200.0, drones=2, pads=4, buildings=4, no_fly_zones=1,
        tasks_per_drone=1, episode_seconds=10.0,
    )
    trainer = PPOTrainer(
        TrainingConfig(
            seed=19, device="cpu", num_envs=2, run_dir=str(tmp_path / "lag-run"),
            model=model_cfg, ppo=ppo_cfg, curriculum=(stage,),
        )
    )
    trainer.train(max_updates=1, save_final_checkpoint=True)
    assert (trainer.checkpoint_dir / "final.pt").exists()
    # Sanity check unused import avoided.
    assert RewardConfig().separation_risk_enabled is False
