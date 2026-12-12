"""Centralized map-CNN + fleet-Transformer actor-critic network."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.nn import functional as F

from dronesim.rl.api import BatchedObservation
from dronesim.training.config import ModelConfig


class GridTokens(nn.Module):
    def forward(self, cells: Tensor) -> Tensor:
        return cells.flatten(2).transpose(1, 2)


class MapEncoder(nn.Module):
    def __init__(self, channels: int, d_model: int, grid: int = 1) -> None:
        super().__init__()
        self.grid = grid
        self.network = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(grid),
            GridTokens(),
            nn.Linear(256, d_model),
        )

        if grid > 1:
            centers = (torch.arange(grid) + 0.5) / grid
            y, x = torch.meshgrid(centers, centers, indexing="ij")
            self.register_buffer("xy", torch.stack((x, y), -1).reshape(-1, 2))
            self.position = nn.Linear(2, d_model)

    def forward(self, map_features: Tensor) -> Tensor:
        # Preserve checkpoint keys of the pooled baseline while projecting each cell.
        cells = self.network(map_features)
        return cells if self.grid == 1 else cells + self.position(self.xy)


class FleetAttention(nn.Module):
    """Per-head additive bias for each (query drone, key drone) pair."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, heads))
        self.out = nn.Linear(width, width)

    def forward(self, tokens: Tensor, states: Tensor, mask: Tensor) -> Tensor:
        batch, count, width = tokens.shape
        # Normalized xyz, velocity, and remaining deadline (feature 20).
        features = torch.cat((states[..., :6], states[..., 20:21]), dim=-1)
        delta = features[:, None, :, :] - features[:, :, None, :]
        distance = torch.linalg.vector_norm(delta[..., :3], dim=-1, keepdim=True)
        bias = self.bias(torch.cat((delta, distance), -1)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        # Avoid fully masked softmax rows for empty fleets on older PyTorch.
        bias = torch.where(mask[:, None, :, None], bias, 0.0)
        qkv = self.qkv(self.norm(tokens)).view(batch, count, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        message = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return tokens + self.out(message.transpose(1, 2).reshape(batch, count, width))


class CloudBrainActorCritic(nn.Module):
    """One centralized policy producing one continuous action per active drone."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        # The no-argument policy is Large. Explicit configs retain the original
        # defaults for custom and pre-coordination checkpoints.
        self.config = config or ModelConfig(
            map_token_grid=8, relation_attention=True, auxiliary_horizon=50
        )
        model = self.config
        self.map_encoder = MapEncoder(model.map_channels, model.d_model, model.map_token_grid)
        if model.map_token_grid > 1:
            self.cross_attention = nn.MultiheadAttention(
                model.d_model, model.num_heads, batch_first=True
            )
            self.query_norm = nn.LayerNorm(model.d_model)
        if model.relation_attention:
            self.fleet_attention = FleetAttention(model.d_model, model.num_heads)
        self.drone_encoder = nn.Sequential(
            nn.Linear(model.drone_state_size, model.d_model),
            nn.GELU(),
            nn.Linear(model.d_model, model.d_model),
        )
        self.map_type_embedding = nn.Parameter(torch.zeros(1, 1, model.d_model))
        self.drone_type_embedding = nn.Parameter(torch.zeros(1, 1, model.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model.d_model,
            nhead=model.num_heads,
            dim_feedforward=model.dim_feedforward,
            dropout=model.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=model.num_layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(model.d_model)
        self.policy_head = nn.Sequential(
            nn.Linear(model.d_model, model.head_hidden_size),
            nn.GELU(),
            nn.Linear(model.head_hidden_size, 3),
        )
        self.value_head = nn.Sequential(
            nn.Linear(model.d_model, model.head_hidden_size),
            nn.GELU(),
            nn.Linear(model.head_hidden_size, 2 if model.auxiliary_horizon else 1),
        )
        self.log_std = nn.Parameter(torch.tensor(model.initial_action_std).log())
        self._initialize()

    def forward(
        self, observation: Mapping[str, Tensor] | BatchedObservation,
        *, detach_value_features: bool = False,
    ) -> tuple[Tensor, Tensor]:
        mean, values = self.forward_values(observation, detach_value_features=detach_value_features)
        return mean, values[:, 0]

    def forward_values(
        self, observation: Mapping[str, Tensor] | BatchedObservation,
        *, detach_value_features: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return all critic predictions for training, primary value first."""
        cells = self.map_encoder(observation["map_feat"])
        map_token = cells.mean(dim=1, keepdim=True) + self.map_type_embedding
        mask = observation["drone_mask"]
        states = observation["drones"].masked_fill(~mask.unsqueeze(-1), 0.0)
        drone_tokens = self.drone_encoder(states) + self.drone_type_embedding
        if self.config.map_token_grid > 1:
            context, _ = self.cross_attention(
                self.query_norm(drone_tokens), cells, cells, need_weights=False
            )
            drone_tokens = drone_tokens + context
        if self.config.relation_attention:
            drone_tokens = self.fleet_attention(drone_tokens, states, mask)
        tokens = torch.cat((map_token, drone_tokens), dim=1)
        map_mask = torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device)
        padding_mask = torch.cat((map_mask, ~observation["drone_mask"]), dim=1)
        encoded = self.output_norm(self.transformer(tokens, src_key_padding_mask=padding_mask))
        action_mean = self.policy_head(encoded[:, 1:])
        value_features = encoded[:, 0].detach() if detach_value_features else encoded[:, 0]
        value = self.value_head(value_features)
        action_mean = torch.where(
            observation["drone_mask"].unsqueeze(-1),
            action_mean,
            torch.zeros_like(action_mean),
        )
        return action_mean, value

    def load_policy_weights(
        self, weights: Mapping[str, Tensor], *, warm_start: bool = False
    ) -> None:
        """Reject incompatible sizes before modifying parameters, even on warm starts."""
        target = self.state_dict()
        if warm_start:
            # Only the old actor and shared backbone transfer. Spatial attention
            # and fleet attention keep their initialization on legacy imports.
            weights = {
                key: value for key, value in weights.items()
                if key != "log_std" and not key.startswith("value_head.")
            }
        missing = target.keys() - weights.keys()
        if warm_start:
            optional = (
                "value_head.", "map_encoder.position.", "cross_attention.",
                "query_norm.", "fleet_attention.",
            )
            missing = {
                key for key in missing
                if key not in {"log_std", "map_encoder.xy"} and not key.startswith(optional)
            }
        incompatible = [
            key for key, value in weights.items()
            if key not in target or target[key].shape != value.shape
        ]
        if missing or incompatible:
            raise ValueError(
                "Checkpoint architecture mismatch. Select the matching --size small/large "
                "or --config (legacy 20M: configs/train_20m.yaml). "
                "Small and Large weights cannot be interchanged. "
                f"First differing keys: {sorted(missing.union(incompatible))[:3]}"
            )
        self.load_state_dict(weights, strict=not warm_start)

    def distribution(self, action_mean: Tensor) -> Normal:
        maximum = self.log_std.new_tensor(self.config.maximum_action_std).log()
        std = torch.minimum(self.log_std.clamp_min(-5.0), maximum).exp().view(1, 1, 3)
        return Normal(action_mean.float(), std)

    @torch.no_grad()
    def constrain_action_std(self, *, reset: bool = False) -> None:
        if reset:
            self.log_std.copy_(self.log_std.new_tensor(self.config.initial_action_std).log())
        maximum = self.log_std.new_tensor(self.config.maximum_action_std).log()
        self.log_std.copy_(torch.minimum(self.log_std.clamp_min(-5.0), maximum))

    @torch.no_grad()
    def act(
        self,
        observation: Mapping[str, Tensor] | BatchedObservation,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mean, value = self(observation)
        distribution = self.distribution(mean)
        raw_action = mean if deterministic else distribution.sample()
        log_probability = distribution.log_prob(raw_action).sum(dim=-1)
        log_probability = torch.where(
            observation["drone_mask"], log_probability, torch.zeros_like(log_probability)
        )
        action = self.decode_actions(raw_action, observation["drone_mask"])
        return action, raw_action, log_probability, value

    def evaluate_actions(
        self,
        observation: Mapping[str, Tensor] | BatchedObservation,
        raw_actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mean, value = self(observation)
        distribution = self.distribution(mean)
        log_probability = distribution.log_prob(raw_actions.float()).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        mask = observation["drone_mask"]
        return (
            torch.where(mask, log_probability, torch.zeros_like(log_probability)),
            torch.where(mask, entropy, torch.zeros_like(entropy)),
            value,
        )

    def decode_actions(self, raw_actions: Tensor, drone_mask: Tensor) -> Tensor:
        normalized = torch.tanh(raw_actions)
        heading = normalized[..., 0] * math.pi
        horizontal_speed = (normalized[..., 1] + 1.0) * (self.config.horizontal_speed_max / 2.0)
        vertical_speed = normalized[..., 2] * self.config.vertical_speed_max
        actions = torch.stack((heading, horizontal_speed, vertical_speed), dim=-1)
        return torch.where(drone_mask.unsqueeze(-1), actions, torch.zeros_like(actions))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
