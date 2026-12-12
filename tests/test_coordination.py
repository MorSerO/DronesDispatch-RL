"""Regression checks for the end-to-end research policy and paired evaluation."""

import json
from dataclasses import replace

import pytest
import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import FleetScenario, TensorDroneEnv, TransportTask
from dronesim.sim.env import FlightPhase
from dronesim.training.behavior import VARIANTS, policy_actions, study, summarize, variants
from dronesim.training.buffer import short_targets
from dronesim.training.config import ModelConfig, load_training_config
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.evaluate import TEST_SEED
from dronesim.training.model import CloudBrainActorCritic
from dronesim.training.trainer import PPOTrainer


def model_config(**kwargs):
    config = ModelConfig(
        d_model=32,
        num_layers=1,
        num_heads=4,
        dim_feedforward=64,
        head_hidden_size=16,
        map_token_grid=8,
        relation_attention=True,
        auxiliary_horizon=3,
    )
    return replace(config, **kwargs)


def research():
    return load_training_config("configs/train_research.yaml")


@pytest.mark.parametrize("grid", [1, 4, 8])
def test_spatial_fleet_permutation_padding_and_gradient(grid):
    torch.manual_seed(21)
    model = CloudBrainActorCritic(model_config(map_token_grid=grid)).eval()
    obs = {
        "map_feat": torch.randn(2, 4, 64, 64),
        "drones": torch.randn(2, 3, 22),
        "drone_mask": torch.tensor([[True, False, True], [False, False, False]]),
    }
    assert model.map_encoder(obs["map_feat"]).shape == (2, grid**2, 32)
    actions, values = model.forward_values(obs)
    assert values.shape == (2, 2)
    assert torch.isfinite(values).all()
    assert not actions[~obs["drone_mask"]].any()
    order = [2, 0, 1]
    states = obs["drones"].masked_fill(~obs["drone_mask"][..., None], 1e6)
    permuted = {**obs, "drones": states[:, order], "drone_mask": obs["drone_mask"][:, order]}
    with torch.no_grad():
        a, v = model(permuted)
    torch.testing.assert_close(a, actions[:, order], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v, values[:, 0], atol=1e-5, rtol=1e-5)
    (actions.sum() + values.sum()).backward()
    assert model.fleet_attention.bias[0].weight.grad.abs().sum() > 0
    if grid > 1:
        assert model.map_encoder.position.weight.grad.abs().sum() > 0
        assert model.cross_attention.in_proj_weight.grad.abs().sum() > 0


def test_short_targets_stop_at_first_done_and_mask_unfinished_rollout_tail():
    rewards = torch.tensor([[1.0, 2.0], [2.0, 3.0], [9.0, 4.0], [5.0, 5.0]])
    dones = torch.tensor([[False, False], [True, False], [False, False], [True, False]])
    targets, valid = short_targets(rewards, dones, 3)
    assert targets[:, 0].tolist() == [3.0, 2.0, 14.0, 5.0]
    assert valid[:, 0].all()
    assert targets[:2, 1].tolist() == [9.0, 12.0]
    assert valid[:, 1].tolist() == [True, True, False, False]


def test_short_horizon_must_fit():
    config = research()
    with pytest.raises(ValueError, match="auxiliary_horizon"):
        replace(config, ppo=replace(config.ppo, rollout_steps=12))


def test_training_with_both_value_targets_and_resume(tmp_path):
    c = research()
    stage = replace(c.curriculum[3], episode_seconds=0.2)
    c = replace(
        c,
        run_dir=str(tmp_path),
        device="cpu",
        num_envs=2,
        model=model_config(),
        curriculum=(stage,),
        ppo=replace(
            c.ppo, rollout_steps=4, minibatch_size=8, update_epochs=1, mixed_precision=False
        ),
    )
    trainer = PPOTrainer(c)
    before = trainer.model.value_head[-1].weight[1].detach().clone()
    trainer.train(max_updates=1)
    assert not torch.equal(before, trainer.model.value_head[-1].weight[1])
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert record["short_value_loss"] > 0
    resumed = PPOTrainer(c)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "final.pt")
    resumed.train(max_updates=2)
    assert resumed.global_steps == 16


def test_variation_reproducible_and_only_changes_deadlines():
    stage = research().curriculum[3]
    original = replace(stage, min_deadline_fraction=1)
    environments = [build_curriculum_env(s, 1, TEST_SEED, "cpu") for s in (stage, stage, original)]
    first, repeated, control = [env.scenarios[0] for env in environments]
    assert first == repeated
    assert first.map_data == control.map_data
    assert len({t.deadline for t in first.tasks[::2]}) > 1
    for task, ref in zip(first.tasks, control.tasks, strict=True):
        assert 0.5 * ref.deadline <= task.deadline <= ref.deadline
        assert replace(task, deadline=ref.deadline) == ref
    for env in environments:
        env.close()


def test_final_default_seed_disjoint_from_validation():
    c = research()
    test = {TEST_SEED + i * 1009 for i in range(128)}
    for index in range(len(c.curriculum)):
        val = {c.seed + index * 100_000 + 1_000_000 + i * 1009 for i in range(64)}
        assert test.isdisjoint(val)


def test_counterfactual_cases_do_not_gate_or_reassign():
    stage = replace(research().curriculum[3], tasks_per_drone=1, max_active_tasks=1)
    env = build_curriculum_env(stage, 1, 7, "cpu")
    cases = variants(env.scenarios[0], stage.deadline_per_leg)
    control = cases["control"]
    for name, case in cases.items():
        assert case.max_active_tasks == stage.drones
        assert case.map_data == control.map_data
        assert case.drone_pad_ids == control.drone_pad_ids
        if name.startswith(("priority", "deadline")):
            field, index = name.split("_")
            for i, task in enumerate(case.tasks):
                ref = control.tasks[i]
                assert (task != ref) == (i == int(index))
                assert replace(task, **{field: getattr(ref, field)}) == ref
    assert len({t.dest_pad for t in cases["shared_pad"].tasks}) == 1
    env.close()


def test_no_peers_hides_other_states_but_preserves_action_layout():
    model = CloudBrainActorCritic(model_config()).eval()
    env = build_curriculum_env(research().curriculum[2], 2, 7, "cpu")
    observation = env.observe()
    a = policy_actions(model, observation, "no_peers")
    observation["drones"][:, 1] += 3
    b = policy_actions(model, observation, "no_peers")
    assert a.shape == (2, 2, 3)
    torch.testing.assert_close(a[:, 0], b[:, 0])
    env.close()


def test_paired_report_handles_non_launch_and_swap_direction():
    model = CloudBrainActorCritic(model_config())
    with torch.no_grad():
        model.policy_head[-1].weight.zero_()
        model.policy_head[-1].bias.zero_()
    stage = replace(research().curriculum[3], episode_seconds=0.1)
    rows = study(model, stage, [2, 4], episodes=3, num_envs=2, seed=7)
    assert len(rows) == 2 * 3 * len(VARIANTS)
    assert all(x["launch_s"] == [None] * x["drones"] for x in rows)
    report = summarize(rows)
    assert report["2"]["paired"]["deadline"]["mean_advance_s"] is None
    assert report["4"]["groups"]["control"]["never_launched_rate"] == 1
    for row in rows:
        if row["drones"] == 2 and row["seed"] == 7:
            if row["variant"] == "priority_0":
                row["launch_s"] = [0.0, 2.0]
            elif row["variant"] == "priority_1":
                row["launch_s"] = [3.0, 1.0]
    assert summarize(rows)["2"]["paired"]["priority"] == {
        "complete_pairs": 1,
        "excluded_pairs": 2,
        "mean_advance_s": 2.0,
        "urgent_first_both_rate": 1.0,
    }


def test_queued_deadlines_count_once_and_partial_reset_clears_only_done_row():
    m = ManualMapBuilder(MapBounds(0, 0, 100, 100)).add_pad(0, 10, 10).add_pad(1, 90, 90).build()
    s = FleetScenario(
        m,
        (0,),
        (
            TransportTask(0, 0, 1, deadline=0.25, drone_id=0),
            TransportTask(1, 1, 0, deadline=0.45, generation_time=0.15, drone_id=0),
        ),
    )
    env = TensorDroneEnv([s, s], device="cpu")
    for _ in range(8):
        env.step(torch.zeros(2, 1, 3))
    assert env.deadline_miss_count.tolist() == [2, 2]
    env.reset_done(torch.tensor([True, False]))
    assert env.deadline_miss_count.tolist() == [0, 2]
    env.close()


def test_separation_counts_steps_even_without_collision():
    env = build_curriculum_env(research().curriculum[2], 1, 7, "cpu")
    env.positions[0, :, :] = torch.tensor([[50.0, 50.0, 80.0], [53.0, 50.0, 80.0]])
    env.phase.fill_(FlightPhase.CRUISE)
    _, _, _, info = env.step(torch.zeros(1, 2, 3))
    assert info["metrics"]["separation_violation_steps"].item() == 1
    assert not info["events"]["drone_collision"].any()
    env.reset_done(torch.tensor([True]))
    assert env.metrics()["separation_violation_steps"].item() == 0
    env.close()
