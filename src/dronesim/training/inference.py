"""Checkpoint-backed deterministic controller for interactive policy viewing."""

from __future__ import annotations

from pathlib import Path

import torch

from dronesim.sim.env import TensorDroneEnv
from dronesim.training.config import TrainingConfig
from dronesim.training.model import CloudBrainActorCritic


class CheckpointController:
    def __init__(
        self,
        config: TrainingConfig,
        checkpoint_path: str | Path,
        device: str | torch.device,
    ) -> None:
        self.device = torch.device(device)
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = CloudBrainActorCritic(config.model).to(self.device)
        self.model.load_policy_weights(state["model"])
        self.model.eval()
        self.amp_enabled = config.ppo.mixed_precision and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if config.ppo.amp_dtype == "bfloat16" else torch.float16

    def act(self, env: TensorDroneEnv) -> torch.Tensor:
        if env.device != self.device:
            raise ValueError(f"policy is on {self.device}, environment is on {env.device}")
        obs = ensure_local_map_observation(env, env.observe(), self.model)
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ),
        ):
            actions, _, _, _ = self.model.act(obs, deterministic=True)
        return actions.float()


def ensure_local_map_observation(
    env: TensorDroneEnv,
    observation: dict[str, torch.Tensor],
    model: CloudBrainActorCritic,
) -> dict[str, torch.Tensor]:
    """Attach model-matched `local_map` if caller constructed an env without local obs."""
    grid = model.config.local_obs_grid_size
    if grid <= 0:
        return observation
    existing = observation.get("local_map")
    if existing is not None and existing.shape[-2:] == (grid, grid):
        return observation
    position = (
        env.positions + env._obs_pos_noise
        if env.config.perturbation.enabled
        else env.positions
    )
    local_map = env.maps.sample_local_patches(
        position,
        env.scenario_batch.drone_mask,
        grid_size=grid,
        radius_m=model.config.local_obs_radius_m,
        altitude_limit=env.config.dynamics.altitude_limit,
    )
    return {**observation, "local_map": local_map}
