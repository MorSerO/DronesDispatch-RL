"""Waiting on the pad is not stagnation, but it is not free either; hovering stays charged."""

from dataclasses import replace

import pytest
import torch

from dronesim.training.config import load_training_config
from dronesim.training.curriculum import build_curriculum_env

C0 = load_training_config("configs/train_small.yaml").curriculum[0]
WAIT = [0.0, 0.0, 0.0]
CLIMB = [0.0, 0.0, 2.0]


def _run(actions: list[list[list[float]]], drones: int = 1):
    stage = replace(C0, drones=drones, pads=max(2, drones), episode_seconds=60.0)
    env = build_curriculum_env(stage, 1, 3, "cpu")
    env.reset(3)
    total, agents = 0.0, torch.zeros(drones)
    for action in actions:
        _, reward, _, info = env.step(torch.tensor([action]))
        total += float(reward[0])
        agents += info["agent_rewards"][0]
    result = total, agents, env.stationary_time[0].clone(), env.policy_wait_time[0].clone()
    env.close()
    return result


def test_chosen_ground_wait_costs_only_time():
    total, _, stationary, waited = _run([[WAIT]] * 200)
    assert waited[0] == pytest.approx(20.0, abs=1e-3)
    assert stationary[0] == 0.0
    assert total == pytest.approx(-0.1 * 20.0, abs=0.1)


def test_hovering_is_still_stagnation():
    _, _, stationary, waited = _run([[CLIMB]] * 30 + [[WAIT]] * 150)
    assert waited[0] == 0.0
    assert stationary[0] > 5.0


def test_exemption_is_per_drone():
    _, agents, stationary, _ = _run([[CLIMB, WAIT]] * 30 + [[WAIT, WAIT]] * 100, drones=2)
    assert stationary[0] > 5.0 and stationary[1] == 0.0
    assert agents[0] < agents[1]
