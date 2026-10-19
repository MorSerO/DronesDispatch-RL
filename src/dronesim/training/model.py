"""Centralized map-CNN + fleet-Transformer actor-critic network."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from dronesim.rl.api import BatchedObservation
from dronesim.training.config import ModelConfig


class MapEncoder(nn.Module):
    def __init__(self, channels: int, d_model: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, d_model),
        )

    def forward(self, map_features: Tensor) -> Tensor:
        return self.network(map_features)


class CloudBrainActorCritic(nn.Module):
    """One centralized policy producing one continuous action per active drone."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        model = self.config
        self.map_encoder = MapEncoder(model.map_channels, model.d_model)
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
            nn.Linear(model.head_hidden_size, 1),
        )
        self.log_std = nn.Parameter(torch.tensor(model.initial_action_std).log())
        self._initialize()

    def forward(
        self, observation: Mapping[str, Tensor] | BatchedObservation,
        *, detach_value_features: bool = False,
    ) -> tuple[Tensor, Tensor]:
        map_token = self.map_encoder(observation["map_feat"]).unsqueeze(1)
        map_token = map_token + self.map_type_embedding
        drone_tokens = self.drone_encoder(observation["drones"])
        drone_tokens = drone_tokens + self.drone_type_embedding
        tokens = torch.cat((map_token, drone_tokens), dim=1)
        map_mask = torch.zeros((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device)
        padding_mask = torch.cat((map_mask, ~observation["drone_mask"]), dim=1)
        encoded = self.output_norm(self.transformer(tokens, src_key_padding_mask=padding_mask))
        action_mean = self.policy_head(encoded[:, 1:])
        value_features = encoded[:, 0].detach() if detach_value_features else encoded[:, 0]
        value = self.value_head(value_features).squeeze(-1)
        action_mean = torch.where(
            observation["drone_mask"].unsqueeze(-1),
            action_mean,
            torch.zeros_like(action_mean),
        )
        return action_mean, value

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
