"""Action-space geometry, periodicity, Jacobian cancellation, and entropy tests."""

from __future__ import annotations

import math

import torch
from torch.distributions import Normal

from dronesim.maps import MapBounds, MapData, Pad
from dronesim.sim import (
    FleetScenario,
    SimulatorConfig,
    TensorDroneEnv,
    TransportTask,
)
from dronesim.sim.config import DynamicsConfig
from dronesim.sim.env import FlightPhase
from dronesim.training.config import ModelConfig
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.ppo import action_imitation_loss


def test_heading_wrap_179_to_minus_179_takes_shortest_2_deg_arc() -> None:
    map_data = MapData(
        name="yaw-wrap",
        bounds=MapBounds(0.0, 0.0, 200.0, 200.0),
        pads=(
            Pad(0, 50.0, 50.0, 0.0, math.radians(179.0)),
            Pad(1, 150.0, 50.0, 0.0, 0.0),
        ),
        buildings=(),
        no_fly_zones=(),
    )
    scenario = FleetScenario(
        name="yaw-wrap",
        map_data=map_data,
        drone_pad_ids=(0,),
        tasks=(TransportTask(0, 0, 1, deadline=100.0, drone_id=0, generation_time=0.0),),
    )
    config = SimulatorConfig(dynamics=DynamicsConfig(dt=0.1, yaw_rate_max=1.5))
    env = TensorDroneEnv([scenario], config=config, device="cpu")
    env.phase.fill_(FlightPhase.CRUISE)
    env.positions[0, 0, 2] = 20.0
    start_yaw = math.radians(179.0)
    env.yaw[0, 0] = start_yaw

    target_yaw = math.radians(-179.0)
    action = torch.tensor([[[target_yaw, 5.0, 0.0]]], dtype=torch.float32)
    env.step(action)

    # Shortest arc from +179 deg to -179 deg is +2 deg (0.0349 rad < yaw_rate_max*dt=0.15 rad).
    expected_delta = math.radians(2.0)
    actual_delta = float(env.yaw[0, 0]) - start_yaw
    assert math.isclose(actual_delta, expected_delta, abs_tol=1e-5)

    # Periodic imitation loss treats +179 deg and -179 deg as 2 deg apart, not 358 deg.
    model = CloudBrainActorCritic(
        ModelConfig(d_model=32, num_layers=1, num_heads=4, dim_feedforward=64, head_hidden_size=32)
    )
    mean_raw = torch.tensor([[[math.atanh(179.0 / 180.0), 0.0, 0.0]]])
    target_same_side = torch.tensor([[[math.radians(177.0), 10.0, 0.0]]])
    target_wrapped = torch.tensor([[[math.radians(-179.0), 10.0, 0.0]]])
    mask = torch.ones((1, 1))
    loss_same = action_imitation_loss(model, mean_raw, target_same_side, mask, torch.tensor(1.0))
    loss_wrap = action_imitation_loss(model, mean_raw, target_wrapped, mask, torch.tensor(1.0))
    assert math.isclose(float(loss_same), float(loss_wrap), rel_tol=1e-4, abs_tol=1e-6)


def test_fixed_tanh_jacobian_cancels_in_ppo_ratio_and_kl() -> None:
    """For fixed bijective tanh+affine squashing a = g(u), log|det J_g(u)| cancels exactly."""
    torch.manual_seed(0)
    mu_old = torch.randn(32, 4, 3, dtype=torch.float64) * 0.5
    mu_new = mu_old + torch.randn(32, 4, 3, dtype=torch.float64) * 0.05
    std_old = torch.tensor([0.12, 0.10, 0.08], dtype=torch.float64).view(1, 1, 3)
    std_new = torch.tensor([0.11, 0.09, 0.07], dtype=torch.float64).view(1, 1, 3)

    dist_old = Normal(mu_old, std_old)
    dist_new = Normal(mu_new, std_new)
    u = dist_old.sample()

    # Physical transform a = scale * tanh(u) + offset, with constant scales (pi, v_h/2, v_z).
    scales = torch.tensor([math.pi, 10.0, 5.0], dtype=torch.float64).view(1, 1, 3)
    # log |det J_g(u)| = sum_d [log(scale_d) + log(1 - tanh^2(u_d))]
    log_abs_det_j = (scales.log() + torch.log((1.0 - torch.tanh(u).square()).clamp_min(1e-12))).sum(
        dim=-1
    )

    logp_u_old = dist_old.log_prob(u).sum(dim=-1)
    logp_u_new = dist_new.log_prob(u).sum(dim=-1)
    logp_a_old = logp_u_old - log_abs_det_j
    logp_a_new = logp_u_new - log_abs_det_j

    ratio_u = (logp_u_new - logp_u_old).exp()
    ratio_a = (logp_a_new - logp_a_old).exp()
    assert torch.allclose(ratio_u, ratio_a, atol=1e-12, rtol=1e-12)

    kl_u = (ratio_u - 1.0) - (logp_u_new - logp_u_old)
    kl_a = (ratio_a - 1.0) - (logp_a_new - logp_a_old)
    assert torch.allclose(kl_u, kl_a, atol=1e-12, rtol=1e-12)


def test_raw_gaussian_entropy_differs_from_squashed_physical_entropy() -> None:
    """Raw Gaussian H(u) is mean-invariant; physical H(a) shrinks near tanh saturation."""
    torch.manual_seed(7)
    std = torch.tensor([0.15, 0.12, 0.10])
    scales = torch.tensor([math.pi, 10.0, 5.0])

    dist_center = Normal(torch.zeros(3), std)
    dist_saturated = Normal(torch.full((3,), 2.5), std)

    raw_h_center = float(dist_center.entropy().sum())
    raw_h_sat = float(dist_saturated.entropy().sum())
    assert math.isclose(raw_h_center, raw_h_sat, abs_tol=1e-6)

    # Monte Carlo estimate of H(a) = H(u) + E[log |det J_g(u)|].
    u_c = dist_center.sample((20_000,))
    u_s = dist_saturated.sample((20_000,))
    log_det_c = (scales.log() + torch.log((1.0 - torch.tanh(u_c).square()).clamp_min(1e-7))).sum(-1)
    log_det_s = (scales.log() + torch.log((1.0 - torch.tanh(u_s).square()).clamp_min(1e-7))).sum(-1)

    phys_h_center = raw_h_center + float(log_det_c.mean())
    phys_h_sat = raw_h_sat + float(log_det_s.mean())
    # Near u=2.5, tanh'(u) << 1 so physical action entropy collapses well below center entropy.
    assert phys_h_sat < phys_h_center - 5.0
    assert abs(phys_h_center - raw_h_center) > 1.0
