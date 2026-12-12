from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from dronesim.maps import ManualMapBuilder, MapBounds
from dronesim.sim import (
    FleetScenario,
    RuleBasedController,
    TensorDroneEnv,
    generate_scenario,
    load_scenario,
    run_baseline,
    save_scenario,
)
from dronesim.sim.env import FlightPhase
from dronesim.sim.tasks import (
    ManualTaskBuilder,
    TaskStreamConfig,
    TransportTask,
    generate_task_chains,
    load_tasks,
    save_tasks,
)


def empty_map():
    return (
        ManualMapBuilder(MapBounds(0, 0, 200, 200), name="empty")
        .add_pad(0, 20, 20)
        .add_pad(1, 180, 20)
        .build()
    )


class TaskAndScenarioTests(unittest.TestCase):
    def test_random_task_chains_are_deterministic_and_contiguous(self) -> None:
        map_data = empty_map()
        first = generate_task_chains(map_data, (0, 1), 3, seed=9)
        second = generate_task_chains(map_data, (0, 1), 3, seed=9)
        self.assertEqual(first, second)
        for drone_id in range(2):
            chain = [task for task in first if task.drone_id == drone_id]
            self.assertEqual(chain[0].origin_pad, drone_id)
            for previous, current in zip(chain[:-1], chain[1:], strict=True):
                self.assertEqual(previous.dest_pad, current.origin_pad)

    def test_manual_task_json_round_trip(self) -> None:
        tasks = ManualTaskBuilder(empty_map()).add(0, 1, drone_id=0).build()
        with tempfile.TemporaryDirectory() as directory:
            path = save_tasks(tasks, Path(directory) / "tasks.json")
            self.assertEqual(load_tasks(path), tasks)

    def test_fixed_task_stream_has_generation_times(self) -> None:
        tasks = generate_task_chains(
            empty_map(),
            (0,),
            3,
            seed=5,
            stream=TaskStreamConfig(mode="fixed", rate=0.2),
        )
        self.assertEqual([task.generation_time for task in tasks], [0.0, 5.0, 10.0])

    def test_scenario_json_round_trip(self) -> None:
        scenario = generate_scenario(empty_map(), 2, 2, seed=8)
        with tempfile.TemporaryDirectory() as directory:
            path = save_scenario(scenario, Path(directory) / "scenario.json")
            loaded = load_scenario(path)
        self.assertEqual(loaded, scenario)


class TensorSimulatorTests(unittest.TestCase):
    def test_reset_and_step_follow_tensor_contract(self) -> None:
        scenario = generate_scenario(empty_map(), num_drones=2, tasks_per_drone=1, seed=3)
        env = TensorDroneEnv([scenario], device="cpu")
        observation, _ = env.reset(seed := 7)
        action = torch.zeros((1, 2, 3), dtype=torch.float32)
        action[:, :, 1] = 5.0
        action[:, :, 2] = 3.0
        next_observation, reward, done, info = env.step(action)

        self.assertEqual(seed, 7)
        self.assertEqual(tuple(observation["map_feat"].shape), (1, 4, 64, 64))
        self.assertEqual(tuple(next_observation["drones"].shape), (1, 2, 22))
        self.assertEqual(tuple(reward.shape), (1,))
        self.assertEqual(tuple(done.shape), (1,))
        self.assertEqual(env.phase.tolist(), [[FlightPhase.TAKEOFF, FlightPhase.TAKEOFF]])
        self.assertGreater(env.positions[0, 0, 0].item(), 20.0)
        self.assertGreater(env.velocities[0, 0, 2].item(), 0.0)
        self.assertLessEqual(env.velocities[0, 0, 2].item(), 0.3)
        self.assertIn("events", info)

    def test_rule_baseline_completes_empty_map_task(self) -> None:
        scenario = generate_scenario(empty_map(), num_drones=1, tasks_per_drone=1, seed=1)
        env = TensorDroneEnv([scenario], device="cpu")
        metrics = run_baseline(env, RuleBasedController(), max_steps=1000)

        self.assertTrue(env.done.item())
        self.assertEqual(metrics["completed_tasks"].item(), 1)
        self.assertEqual(metrics["collision_count"].item(), 0)
        self.assertEqual(metrics["altitude_violation_count"].item(), 0)

    def test_building_collision_terminates_episode(self) -> None:
        map_data = (
            ManualMapBuilder(MapBounds(0, 0, 200, 200))
            .add_building(80, 80, 120, 120, 50)
            .add_pad(0, 20, 20)
            .add_pad(1, 180, 180)
            .build()
        )
        env = TensorDroneEnv([generate_scenario(map_data, 1, 1, 2)], device="cpu")
        env.positions[0, 0] = torch.tensor([100.0, 100.0, 20.0])
        env.phase[0, 0] = FlightPhase.CRUISE
        action = torch.zeros((1, 1, 3))
        _, _, done, info = env.step(action)

        self.assertTrue(done.item())
        self.assertTrue(info["events"]["building_collision"].item())
        self.assertEqual(env.collision_count.item(), 1)

    def test_action_device_and_shape_are_checked(self) -> None:
        env = TensorDroneEnv([generate_scenario(empty_map(), 1, 1, 2)], device="cpu")
        with self.assertRaisesRegex(ValueError, "actions shape"):
            env.step(torch.zeros((1, 2, 3)))

    def test_partial_reset_only_resets_finished_environments(self) -> None:
        scenarios = [generate_scenario(empty_map(), 1, 1, seed) for seed in (1, 2)]
        env = TensorDroneEnv(scenarios, device="cpu")
        env.positions[0, 0, 2] = 30.0
        env.positions[1, 0, 2] = 40.0
        env.done[0] = True
        env.reset_done(torch.tensor([True, False]))
        self.assertEqual(env.positions[0, 0, 2].item(), 0.0)
        self.assertEqual(env.positions[1, 0, 2].item(), 40.0)
        self.assertFalse(env.done[0].item())

    def test_cloud_controls_each_drone_liftoff_time(self) -> None:
        scenario = generate_scenario(empty_map(), 3, 1, seed=2)
        env = TensorDroneEnv([scenario], device="cpu")
        actions = torch.zeros((1, 3, 3))
        actions[0, 0] = torch.tensor([0.0, 5.0, 2.0])
        env.step(actions)
        self.assertEqual(
            env.phase.tolist(),
            [[FlightPhase.TAKEOFF, FlightPhase.GROUND, FlightPhase.GROUND]],
        )
        self.assertGreater(env.positions[0, 0, 0].item(), 20.0)
        self.assertEqual(env.positions[0, 1, 2].item(), 0.0)
        self.assertFalse(env.done.item())

    def test_grounded_drone_can_wait_without_automatic_takeoff(self) -> None:
        env = TensorDroneEnv([generate_scenario(empty_map(), 1, 1, 2)], device="cpu")
        for _step in range(20):
            env.step(torch.zeros((1, 1, 3)))
        self.assertEqual(env.phase.item(), FlightPhase.GROUND)
        self.assertEqual(env.positions[0, 0].tolist(), [20.0, 20.0, 0.0])

    def test_landing_label_does_not_override_climb_command(self) -> None:
        env = TensorDroneEnv([generate_scenario(empty_map(), 1, 1, 2)], device="cpu")
        env.positions[0, 0] = torch.tensor([175.0, 20.0, 5.0])
        env.phase[0, 0] = FlightPhase.LANDING
        actions = torch.tensor([[[0.0, 4.0, 2.0]]])
        env.step(actions)
        self.assertEqual(env.phase.item(), FlightPhase.CRUISE)
        self.assertGreater(env.velocities[0, 0, 2].item(), 0.0)

    def test_task_stream_respects_max_active_limit(self) -> None:
        scenario = generate_scenario(
            empty_map(),
            3,
            1,
            seed=2,
            task_stream=TaskStreamConfig(max_active=1),
        )
        env = TensorDroneEnv([scenario], device="cpu")
        actions = torch.zeros((1, 3, 3))
        actions[:, :, 2] = 2.0
        env.step(actions)
        self.assertEqual((env.phase == FlightPhase.TAKEOFF).sum().item(), 1)
        self.assertEqual((env.phase == FlightPhase.GROUND).sum().item(), 2)

    def test_task_is_unavailable_before_generation_time(self) -> None:
        task = TransportTask(0, 0, 1, deadline=20.0, drone_id=0, generation_time=5.0)
        scenario = FleetScenario(empty_map(), (0,), (task,))
        env = TensorDroneEnv([scenario], device="cpu")
        observation, _ = env.reset()
        self.assertEqual(
            observation["drones"][0, 0, 14:20].tolist(),
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        actions = torch.tensor([[[0.0, 5.0, 2.0]]])
        for _step in range(20):
            env.step(actions)
        self.assertEqual(env.phase.item(), FlightPhase.GROUND)
        env.elapsed_time.fill_(5.0)
        observation, _, _, _ = env.step(actions)
        self.assertEqual(env.phase.item(), FlightPhase.TAKEOFF)
        self.assertGreater(observation["drones"][0, 0, 17].item(), 0.0)
        self.assertGreater(observation["drones"][0, 0, 18].item(), 0.0)
        self.assertGreater(observation["drones"][0, 0, 19].item(), 0.0)

    def test_payload_reduces_performance_and_is_observable(self) -> None:
        light = FleetScenario(
            empty_map(),
            (0,),
            (TransportTask(0, 0, 1, payload_kg=1.0, priority=1, drone_id=0),),
        )
        heavy = FleetScenario(
            empty_map(),
            (0,),
            (TransportTask(0, 0, 1, payload_kg=5.0, priority=3, drone_id=0),),
        )
        env = TensorDroneEnv([light, heavy], device="cpu")
        observation, _ = env.reset()
        self.assertAlmostEqual(observation["drones"][0, 0, 18].item(), 0.2, places=5)
        self.assertAlmostEqual(observation["drones"][1, 0, 18].item(), 1.0, places=5)
        self.assertLess(
            observation["drones"][0, 0, 19].item(),
            observation["drones"][1, 0, 19].item(),
        )
        actions = torch.tensor([[[0.0, 20.0, 5.0]], [[0.0, 20.0, 5.0]]])
        env.step(actions)
        light_speed = torch.linalg.vector_norm(env.velocities[0, 0]).item()
        heavy_speed = torch.linalg.vector_norm(env.velocities[1, 0]).item()
        self.assertGreater(light_speed, heavy_speed)
        self.assertGreater(env.energy_consumed[1].item(), env.energy_consumed[0].item())

    def test_priority_increases_completion_reward(self) -> None:
        scenarios = [
            FleetScenario(
                empty_map(),
                (0,),
                (TransportTask(0, 0, 1, priority=priority, drone_id=0),),
            )
            for priority in (1, 3)
        ]
        env = TensorDroneEnv(scenarios, device="cpu")
        env.positions[:, 0] = torch.tensor([180.0, 20.0, 0.2])
        env.phase[:, 0] = FlightPhase.CRUISE
        _, reward, _, info = env.step(torch.tensor([[[0.0, 0.0, -1.0]], [[0.0, 0.0, -1.0]]]))
        self.assertGreater(info["events"]["priority_weight"][1, 0].item(), 1.0)
        self.assertGreater(reward[1].item(), reward[0].item() + 40.0)

    def test_later_delivery_receives_larger_penalty(self) -> None:
        task = TransportTask(0, 0, 1, deadline=1.0, drone_id=0)
        scenario = FleetScenario(empty_map(), (0,), (task,))

        def deliver_at(elapsed: float):
            env = TensorDroneEnv([scenario], device="cpu")
            env.positions[0, 0] = torch.tensor([180.0, 20.0, 0.2])
            env.phase[0, 0] = FlightPhase.CRUISE
            env.elapsed_time.fill_(elapsed)
            _, reward, _, info = env.step(torch.tensor([[[0.0, 0.0, -1.0]]]))
            return reward.item(), info, env.metrics()

        early_reward, _, early_metrics = deliver_at(0.5)
        late_reward, late_info, late_metrics = deliver_at(5.0)
        self.assertGreater(early_reward, late_reward)
        self.assertEqual(early_metrics["total_lateness"].item(), 0.0)
        self.assertGreater(late_metrics["total_lateness"].item(), 4.0)
        self.assertGreater(late_info["events"]["task_lateness"].item(), 4.0)

    def test_exploration_beats_stagnation_after_grace_period(self) -> None:
        scenario = generate_scenario(empty_map(), 1, 1, seed=2)
        env = TensorDroneEnv([scenario, scenario], device="cpu")
        env.positions[:, 0] = torch.tensor([24.99, 20.0, 10.0])
        env.best_task_cost = env._navigation_cost(env.positions, env.target_positions)
        env.phase[:, 0] = FlightPhase.CRUISE
        env.stationary_time[0, 0] = env.config.reward.stagnation_grace_seconds
        actions = torch.tensor([[[0.0, 0.0, 0.0]], [[0.0, 5.0, 0.0]]])
        _, reward, _, info = env.step(actions)
        self.assertTrue(info["events"]["stagnating"][0, 0].item())
        self.assertTrue(info["events"]["new_exploration_cell"][1, 0].item())
        self.assertGreater(reward[1].item(), reward[0].item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_parallel_step(self) -> None:
        scenarios = [generate_scenario(empty_map(), 4, 2, seed) for seed in range(16)]
        env = TensorDroneEnv(scenarios, device="cuda:0")
        controller = RuleBasedController()
        for _step in range(20):
            observation, _, _, _ = env.step(controller.act(env))
        self.assertEqual(observation["drones"].device.type, "cuda")
        self.assertEqual(tuple(observation["drones"].shape), (16, 4, 22))
        self.assertTrue(torch.isfinite(observation["drones"]).all().item())


if __name__ == "__main__":
    unittest.main()
