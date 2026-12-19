"""Per-stage teachers: the replanning planner, trainer selection and the removal gate."""

import json
import math
from dataclasses import replace

import pytest
import torch

from dronesim.maps import Building, MapBounds, MapData, Pad
from dronesim.sim import (
    FleetScenario,
    RuleBasedController,
    SpatioTemporalPlannerController,
    TensorDroneEnv,
    TransportTask,
)
from dronesim.training.config import (
    CurriculumStage,
    ModelConfig,
    PPOConfig,
    TrainingConfig,
    load_training_config,
)
from dronesim.training.curriculum import build_curriculum_env
from dronesim.training.trainer import PPOTrainer

C1 = load_training_config("configs/train_small.yaml").curriculum[1]


def _teacher() -> SpatioTemporalPlannerController:
    return SpatioTemporalPlannerController(replan=True, grid_resolution=48)


def _fly(env, controller, steps: int) -> None:
    for _ in range(steps):
        env.step(controller.act(env))


def test_replanning_labels_depend_only_on_the_current_state():
    env = build_curriculum_env(C1, 4, 11, "cpu")
    env.reset(11)
    veteran = _teacher()
    _fly(env, veteran, 60)
    # A push off the route must not leave the teacher following a remembered path.
    env.positions[:, 0, :2] += torch.tensor([9.0, -7.0])
    assert torch.equal(veteran.act(env), _teacher().act(env))
    # Same after an episode restart, where a fixed route would resume at its last waypoint.
    env.reset_done(torch.ones(4, dtype=torch.bool))
    _fly(env, veteran, 12)
    assert torch.equal(veteran.act(env), _teacher().act(env))


def test_replanning_cache_is_dropped_when_maps_change():
    teacher = _teacher()
    first = build_curriculum_env(C1, 3, 11, "cpu")
    first.reset(11)
    _fly(first, teacher, 15)
    second = build_curriculum_env(C1, 3, 999, "cpu")
    second.reset(999)
    _fly(second, teacher, 15)
    assert torch.equal(teacher.act(second), _teacher().act(second))


def test_replanning_teacher_completes_single_drone_maps_with_buildings():
    env = build_curriculum_env(C1, 12, 5_000_043, "cpu")
    env.reset(5_000_043)
    teacher = _teacher()
    for _ in range(env.config.max_episode_steps):
        _, _, done, _ = env.step(teacher.act(env))
        if done.all():
            break
    assert env.metrics()["success_rate"].min() == 1.0


@pytest.mark.parametrize("blocked", [False, True])
def test_teacher_only_detours_when_an_obstacle_is_in_the_way(blocked):
    """Same flight, same tall building: beside the route it must not bend the path at all."""
    south = 85.0 if blocked else 30.0
    map_data = MapData(
        bounds=MapBounds(0.0, 0.0, 180.0, 180.0),
        buildings=(Building(85.0, south, 95.0, south + 10.0, 90.0),),
        pads=(Pad(0, 20.0, 90.0), Pad(1, 160.0, 93.0)),
    )
    scenario = FleetScenario(
        map_data=map_data, drone_pad_ids=(0,),
        tasks=(TransportTask(0, 0, 1, deadline=170.0, drone_id=0),),
    )
    env = TensorDroneEnv([scenario], device="cpu")
    env.reset(0)
    teacher = _teacher()
    bends = []
    for _ in range(1200):
        action = teacher.act(env)
        dx, dy = (env.target_positions[0, 0, :2] - env.positions[0, 0, :2]).tolist()
        if float(env.positions[0, 0, 2]) > 1.0 and math.hypot(dx, dy) > 25.0:
            error = float(action[0, 0, 0]) - math.atan2(dy, dx)
            bends.append(abs(math.degrees(math.atan2(math.sin(error), math.cos(error)))))
        if env.step(action)[2].all():
            break
    assert float(env.metrics()["success_rate"][0]) == 1.0
    assert len(bends) > 50
    assert (max(bends) > 10.0) if blocked else (max(bends) < 0.1)


def test_default_planner_keeps_the_fixed_route_baseline():
    assert SpatioTemporalPlannerController().replan is False


def _config(directory, **stage_options) -> TrainingConfig:
    base = CurriculumStage(
        name="first", map_size=120, drones=1, pads=2, buildings=0, no_fly_zones=0,
        tasks_per_drone=1, episode_seconds=0.1, teacher_env_steps=2, teacher_eval_interval_steps=1,
    )
    return TrainingConfig(
        device="cpu", num_envs=2, run_dir=str(directory), evaluation_num_envs=2,
        model=ModelConfig(d_model=32, num_layers=1, num_heads=4, dim_feedforward=64,
                          head_hidden_size=16),
        ppo=PPOConfig(total_env_steps=16, rollout_steps=1, update_epochs=1, minibatch_size=2,
                      auto_minibatch=False, mixed_precision=False, critic_warmup_updates=1,
                      auxiliary_coefficient=0.0),
        curriculum=(base, replace(base, name="second", buildings=1, teacher="planner",
                                  **stage_options)),
    )


def _close(trainer: PPOTrainer) -> None:
    trainer.writer.close()
    trainer.env.close()


def test_trainer_uses_each_stage_teacher_and_restores_it(tmp_path):
    config = _config(tmp_path / "run")
    trainer = PPOTrainer(config)
    assert isinstance(trainer.teacher, RuleBasedController)
    trainer.teacher_completed = True
    trainer._advance_stage("test")
    assert isinstance(trainer.teacher, SpatioTemporalPlannerController) and trainer.teacher.replan
    assert trainer._using_teacher() and trainer.teacher_buffer is not None
    trainer._collect_teacher_rollout()
    path = trainer.save_checkpoint(tmp_path / "second.pt")
    _close(trainer)
    resumed = PPOTrainer(config)
    resumed.load_checkpoint(path)
    assert isinstance(resumed.teacher, SpatioTemporalPlannerController)
    assert resumed._using_teacher()
    _close(resumed)


@pytest.mark.parametrize(("gate", "removed"), [(0.0, False), (0.8, True)])
def test_teacher_gate_can_differ_from_the_promotion_threshold(tmp_path, monkeypatch, gate, removed):
    trainer = PPOTrainer(_config(tmp_path / "run", teacher_success_threshold=gate))
    trainer.stage_index = 1
    trainer.stage_steps = 2
    monkeypatch.setattr(trainer, "_evaluate_student", lambda: {"student": 0.85})
    assert trainer._check_student(teacher_mode=True) is removed
    _close(trainer)


@pytest.mark.parametrize("score", [0.5, 1.0])
def test_teacher_limit_stops_only_an_unqualified_student(tmp_path, monkeypatch, score):
    config = _config(tmp_path / "run")
    first = replace(config.curriculum[0], teacher_max_env_steps=4)
    trainer = PPOTrainer(replace(config, curriculum=(first,)))
    monkeypatch.setattr(trainer, "_evaluate_student", lambda: {"student": score})
    trainer.train()
    failure = tmp_path / "run" / "teacher_failed.json"
    if score < first.success_threshold:
        assert not trainer.teacher_completed and trainer.stage_index == 0
        assert trainer.global_steps == 4  # the limit, not the 16-step budget
        assert json.loads(failure.read_text())["best_student_score"] == score
        assert (tmp_path / "run" / "checkpoints" / "best-student.pt").exists()
    else:
        assert trainer.teacher_completed and trainer.global_steps == 16
        assert not failure.exists()


@pytest.mark.parametrize(
    "options",
    [
        {"teacher": "expert"},
        {"teacher_success_threshold": 1.5},
        {"teacher_env_steps": 10, "teacher_max_env_steps": 10},
    ],
)
def test_invalid_teacher_settings_are_rejected(options):
    with pytest.raises(ValueError):
        replace(C1, **options)


def test_stage_cap_counts_only_autonomous_steps(tmp_path):
    config = _config(tmp_path / "run", min_env_steps=1, max_env_steps=10)
    last = replace(config.curriculum[1], name="third")
    trainer = PPOTrainer(replace(config, curriculum=(*config.curriculum, last)))
    trainer.stage_index = 1
    trainer.teacher_completed = True
    trainer.stage_steps = 50  # mostly demonstration
    trainer.ppo_stage_steps = 9
    assert trainer._assess_curriculum(batch_steps=2) is None
    trainer.ppo_stage_steps = 10
    assert trainer._assess_curriculum(batch_steps=2) == "safety_limit"
    _close(trainer)
