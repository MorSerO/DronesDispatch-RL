"""Hand-calculated tests for real termination, external truncation, and rollout slices."""

from __future__ import annotations

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.config import RewardConfig, SimulatorConfig
from dronesim.sim.env import FlightPhase
from dronesim.training.buffer import RolloutBuffer, short_targets
from dronesim.training.config import CurriculumStage, ModelConfig, PPOConfig, TrainingConfig
from dronesim.training.trainer import PPOTrainer


def _simple_scenario() -> FleetScenario:
    m = (
        ManualMapBuilder(MapBounds(0, 0, 100, 100))
        .add_pad(0, 10, 10)
        .add_pad(1, 90, 90)
        .build()
    )
    return FleetScenario(m, (0,), (TransportTask(0, 0, 1, deadline=50.0, drone_id=0),))


def test_env_distinguishes_terminated_and_truncated_flags() -> None:
    """Timeout sets truncated=True, terminated=False; collision/completion sets terminated=True."""
    s = _simple_scenario()
    # Env 0: external timeout on step 1; Env 1: completes task on step 1; Env 2: crashes on step 1.
    env = TensorDroneEnv(
        [s, s, s],
        config=SimulatorConfig(
            max_episode_steps=1,
            reward=RewardConfig(unfinished_task_on_truncation=False),
        ),
        device="cpu",
    )
    try:
        # Env 0 stays on ground -> hits max_episode_steps=1 -> truncated.
        # Env 1 touches down on pad 1 -> all_tasks_complete -> terminated (not truncated).
        env.positions[1, 0] = torch.tensor([90.0, 90.0, 0.1])
        env.phase[1, 0] = FlightPhase.CRUISE
        # Env 2 flies outside bounds -> boundary violation -> terminated (not truncated).
        env.positions[2, 0] = torch.tensor([-5.0, 10.0, 20.0])
        env.phase[2, 0] = FlightPhase.CRUISE

        actions = torch.tensor([[[0.0, 0.0, 0.0]], [[0.0, 0.0, -1.0]], [[0.0, 0.0, 0.0]]])
        _, reward, done, info = env.step(actions)
        assert done.tolist() == [True, True, True]
        assert info["terminated"].tolist() == [False, True, True]
        assert info["truncated"].tolist() == [True, False, False]
        # With unfinished_task_on_truncation=False, env 0 avoids the -100 unfinished penalty.
        assert reward[0].item() > -10.0
    finally:
        env.close()


def test_mixed_batch_gae_and_short_targets_exact_hand_calculation() -> None:
    """Verify exact GAE and short-horizon targets for terminated, truncated, and rollout slice."""
    # Batch of 3 envs, rollout length 4, gamma=0.5, lambda=0.5.
    # Env 0: real termination at step 1 (r=[1, 2, 10, 20], v=[0.5, 1.0, 2.0, 3.0], last_v=4.0)
    # Env 1: external truncation at step 1 with pre-reset V(s_final)=8.0
    #        (r=[1, 2, 10, 20], v=[0.5, 1.0, 2.0, 3.0], last_v=4.0)
    # Env 2: no episode end, ordinary rollout slice at step 3 (last_v=4.0)
    maps = torch.zeros(3, 4, 64, 64)
    mask = torch.ones(3, 1, dtype=torch.bool)
    buf = RolloutBuffer(4, 3, 1, 22, maps, mask)

    rewards = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [10.0, 10.0, 10.0],
            [20.0, 20.0, 20.0],
        ]
    )
    values = torch.tensor(
        [
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ]
    )
    terminated = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [False, False, False],
            [False, False, False],
        ]
    )
    truncated = torch.tensor(
        [
            [False, False, False],
            [False, True, False],
            [False, False, False],
            [False, False, False],
        ]
    )
    trunc_boot = torch.zeros(4, 3)
    trunc_boot[1, 1] = 8.0

    for t in range(4):
        buf.add(
            torch.zeros(3, 1, 22),
            torch.zeros(3, 1, 3),
            torch.zeros(3, 1),
            rewards[t],
            terminated[t] | truncated[t],
            values[t],
            terminated=terminated[t],
            truncated=truncated[t],
            truncated_bootstrap_values=trunc_boot[t],
        )

    last_v = torch.tensor([4.0, 4.0, 4.0])
    buf.compute_gae(last_v, gamma=0.5, gae_lambda=0.5, auxiliary_horizon=3)

    # Hand-calculated GAE (gamma=0.5, lambda=0.5, gl=0.25):
    # Env 0 (terminated at t=1):
    #   t=3: d3 = 20 + 0.5*4 - 3 = 19, A3 = 19
    #   t=2: d2 = 10 + 0.5*3 - 2 = 9.5, A2 = 9.5 + 0.25*19 = 14.25
    #   t=1 (term): d1 = 2 + 0 - 1 = 1, A1 = 1 (NO leak from A2=14.25!)
    #   t=0: d0 = 1 + 0.5*1 - 0.5 = 1, A0 = 1 + 0.25*1 = 1.25
    torch.testing.assert_close(
        buf.advantages[:, 0], torch.tensor([1.25, 1.0, 14.25, 19.0])
    )

    # Env 1 (truncated at t=1 with pre-reset V_final=8.0):
    #   t=3: A3 = 19.0
    #   t=2: A2 = 14.25
    #   t=1 (trunc): d1 = 2 + 0.5*8.0 - 1 = 5.0, A1 = 5.0 (NO leak from A2=14.25 or V2=2.0!)
    #   t=0: d0 = 1 + 0.5*1 - 0.5 = 1.0, A0 = 1.0 + 0.25*5.0 = 2.25
    torch.testing.assert_close(
        buf.advantages[:, 1], torch.tensor([2.25, 5.0, 14.25, 19.0])
    )

    # Env 2 (no episode end, ordinary rollout slice):
    #   t=3: A3 = 19.0
    #   t=2: A2 = 14.25
    #   t=1: d1 = 2 + 0.5*2 - 1 = 2.0, A1 = 2.0 + 0.25*14.25 = 5.5625
    #   t=0: d0 = 1 + 0.5*1 - 0.5 = 1.0, A0 = 1.0 + 0.25*5.5625 = 2.390625
    torch.testing.assert_close(
        buf.advantages[:, 2], torch.tensor([2.390625, 5.5625, 14.25, 19.0])
    )

    # Short-horizon targets (H=3):
    # Env 0: terminated at t=1 -> t=0 valid (1+2=3), t=1 valid (2), t=2/3 tail (False)
    # Env 1: truncated at t=1 -> t=0,1 cut short by truncation (False), t=2,3 tail (False)
    # Env 2: continuous -> t=0 valid (1+2+10=13), t=1 valid (2+10+20=32), t=2,3 tail (False)
    assert buf.short_valid[:, 0].tolist() == [True, True, False, False]
    torch.testing.assert_close(buf.short_returns[:2, 0], torch.tensor([3.0, 2.0]))
    assert buf.short_valid[:, 1].tolist() == [False, False, False, False]
    assert buf.short_valid[:, 2].tolist() == [True, True, False, False]
    torch.testing.assert_close(buf.short_returns[:2, 2], torch.tensor([13.0, 32.0]))


def test_short_targets_full_window_before_truncation_is_valid() -> None:
    """When truncation happens at step 3 and H=3, steps 0 and 1 have full 3-step windows."""
    rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    terminated = torch.tensor([[False], [False], [False], [False]])
    truncated = torch.tensor([[False], [False], [False], [True]])
    targets, valid = short_targets(rewards, terminated | truncated, 3, truncated=truncated)
    assert valid[:, 0].tolist() == [True, True, False, False]
    torch.testing.assert_close(targets[:2, 0], torch.tensor([6.0, 9.0]))


def test_trainer_bootstraps_from_pre_reset_observation_on_truncation(tmp_path) -> None:
    """Trainer evaluates pre-reset final observation on truncation, never post-reset state."""
    stage = CurriculumStage(
        name="trunc_smoke",
        map_size=120,
        drones=1,
        pads=2,
        buildings=0,
        no_fly_zones=0,
        tasks_per_drone=1,
        episode_seconds=0.2,  # 2 steps -> truncates on step 1
        min_env_steps=10,
    )
    config = TrainingConfig(
        device="cpu",
        num_envs=1,
        run_dir=str(tmp_path),
        model=ModelConfig(
            d_model=32,
            num_layers=1,
            num_heads=4,
            dim_feedforward=64,
            head_hidden_size=16,
            map_token_grid=4,
            relation_attention=True,
            auxiliary_horizon=2,
        ),
        ppo=PPOConfig(
            total_env_steps=8,
            rollout_steps=4,
            update_epochs=1,
            minibatch_size=4,
            auto_minibatch=False,
            mixed_precision=False,
            critic_warmup_updates=0,
        ),
        curriculum=(stage,),
    )
    trainer = PPOTrainer(config)
    try:
        # Force the drone to lift off on step 0 so pre-reset state (z > 0) differs from reset (z=0).
        with torch.no_grad():
            trainer.model.policy_head[-1].bias.copy_(torch.tensor([0.0, 0.5, 2.0]))
            # Make value head sensitive to drone state so pre-reset vs post-reset values differ.
            trainer.model.value_head[-1].weight.fill_(0.5)
        trainer._collect_rollout()
        assert trainer.buffer.truncated[1, 0].item()
        assert not trainer.buffer.terminated[1, 0].item()
        # Post-reset state at step 2 has z=0, whereas truncated bootstrap came from pre-reset z>0.
        reset_value = trainer.buffer.values[2, 0]
        boot_value = trainer.buffer.truncated_bootstrap_values[1, 0]
        assert not torch.isclose(boot_value, reset_value)
    finally:
        trainer.writer.close()
        trainer.env.close()
