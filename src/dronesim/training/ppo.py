"""PPO loss and optimizer for the centralized Transformer actor-critic."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from dronesim.training.buffer import RolloutBatch, RolloutBuffer, TeacherBuffer
from dronesim.training.config import PPOConfig
from dronesim.training.model import CloudBrainActorCritic


@dataclass(frozen=True, slots=True)
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    approximate_kl: float
    clip_fraction: float
    grad_norm: float
    epochs_completed: int
    post_update_kl: float = 0.0
    optimizer_steps: int = 0
    imitation_loss: float = 0.0
    short_value_loss: float = 0.0


def short_value_loss(values: torch.Tensor, batch: RolloutBatch) -> torch.Tensor:
    if values.shape[-1] == 1:
        return values.new_zeros(())
    if batch.short_returns is None or batch.short_valid is None:
        raise ValueError("missing finite-horizon targets")
    error = values[:, 1].float() - batch.short_returns
    return 0.5 * (error.square() * batch.short_valid).sum() / batch.short_valid.sum().clamp_min(1)


class PPOOptimizer:
    def __init__(
        self,
        model: CloudBrainActorCritic,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, eps=1e-5, weight_decay=0.0
        )
        self.amp_enabled = config.mixed_precision and device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
        scaler_enabled = self.amp_enabled and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    def imitate(
        self, buffer: TeacherBuffer, minibatch_size: int, epochs: int = 1
    ) -> float:
        """Fit the actor to safe teacher actions; no PPO ratios or critic targets."""

        if buffer.position == 0:
            raise ValueError("teacher buffer is empty")
        total_loss = 0.0
        updates = 0
        for _epoch in range(epochs):
            for observation, teacher_action in buffer.minibatches(minibatch_size):
                mask = observation["drone_mask"].float()
                active_count = mask.sum().clamp_min(1.0)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    mean, _value = self.model(observation)
                    loss = action_imitation_loss(
                        self.model, mean, teacher_action, mask, active_count
                    )
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                total_loss += float(loss.detach())
                updates += 1
        return total_loss / updates

    def pretrain_value(self, buffer: RolloutBuffer, minibatch_size: int) -> PPOUpdateMetrics:
        """Fit only the value head, leaving the policy and shared representation intact."""
        if buffer.position != buffer.rollout_steps:
            raise ValueError("critic pretraining requires a complete rollout")
        self.model.eval()
        losses, gradients, short_losses = [], [], []
        for _epoch in range(self.config.critic_pretrain_epochs):
            for batch in buffer.minibatches(minibatch_size):
                with torch.autocast(
                    self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                ):
                    _, values = self.model.forward_values(
                        batch.observation, detach_value_features=True
                    )
                    short_loss = short_value_loss(values, batch)
                    primary = 0.5 * (values[:, 0].float() - batch.returns).square().mean()
                    loss = primary + self.config.auxiliary_coefficient * short_loss
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                gradient = torch.nn.utils.clip_grad_norm_(
                    self.model.value_head.parameters(), self.config.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                losses.append(float(primary.detach()))
                short_losses.append(float(short_loss.detach()))
                gradients.append(float(gradient))
        return PPOUpdateMetrics(
            0.0, sum(losses) / len(losses), 0.0, 0.0, 0.0,
            sum(gradients) / len(gradients), self.config.critic_pretrain_epochs,
            optimizer_steps=len(losses), short_value_loss=sum(short_losses) / len(short_losses),
        )

    def update(
        self, buffer: RolloutBuffer, minibatch_size: int,
        *, imitation_coefficient: float = 0.0,
    ) -> PPOUpdateMetrics:
        config = self.config
        if buffer.position != buffer.rollout_steps:
            raise ValueError("PPO requires a complete rollout")
        # Match rollout mode even when a nonzero dropout was configured.
        self.model.eval()
        if imitation_coefficient and not buffer.has_teacher_actions:
            raise ValueError("PPO imitation requires teacher labels for every rollout state")
        totals = {
            "policy": 0.0,
            "value": 0.0,
            "short": 0.0,
            "entropy": 0.0,
            "kl": 0.0,
            "clip": 0.0,
            "grad": 0.0,
            "imitation": 0.0,
        }
        updates = 0
        epochs_completed = 0
        stop_early = False
        advantages = buffer.advantages
        if config.normalize_advantages:
            buffer.advantages.copy_(
                (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            )

        for epoch in range(config.update_epochs):
            for batch in buffer.minibatches(minibatch_size):
                mask = batch.observation["drone_mask"]
                mask_float = mask.to(torch.float32)
                active_count = mask_float.sum().clamp_min(1.0)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    mean, values = self.model.forward_values(batch.observation)
                    new_value = values[:, 0]
                    short_loss = short_value_loss(values, batch)
                    distribution = self.model.distribution(mean)
                    new_log_probability = distribution.log_prob(batch.raw_actions).sum(-1)
                    entropy = distribution.entropy().sum(-1)
                    log_ratio = new_log_probability - batch.old_log_probabilities
                    ratio = log_ratio.exp()
                    approximate_kl = (((ratio - 1.0) - log_ratio) * mask_float).sum()
                    approximate_kl = approximate_kl / active_count
                    # Check before applying another update to a policy already outside the limit.
                    if float(approximate_kl.detach()) > config.target_kl:
                        stop_early = True
                        break
                    expanded_advantage = batch.advantages[:, None]
                    unclipped = -expanded_advantage * ratio
                    clipped = -expanded_advantage * ratio.clamp(
                        1.0 - config.clip_coefficient,
                        1.0 + config.clip_coefficient,
                    )
                    policy_loss = (torch.maximum(unclipped, clipped) * mask_float).sum()
                    policy_loss = policy_loss / active_count
                    entropy_mean = (entropy * mask_float).sum() / active_count

                    value_delta = new_value - batch.old_values
                    clipped_value = batch.old_values + value_delta.clamp(
                        -config.value_clip_coefficient,
                        config.value_clip_coefficient,
                    )
                    value_loss_unclipped = (new_value - batch.returns).square()
                    value_loss_clipped = (clipped_value - batch.returns).square()
                    value_loss = (
                        0.5 * torch.maximum(value_loss_unclipped, value_loss_clipped).mean()
                    )
                    imitation_loss = mean.new_zeros(())
                    if imitation_coefficient:
                        imitation_loss = action_imitation_loss(
                            self.model, mean, batch.teacher_actions, mask_float, active_count
                        )
                    loss = (
                        policy_loss
                        + config.value_loss_coefficient * value_loss
                        + config.auxiliary_coefficient * short_loss
                        - config.entropy_coefficient * entropy_mean
                        + imitation_coefficient * imitation_loss
                    )

                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), config.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.model.constrain_action_std()

                with torch.no_grad():
                    approximate_kl = ((ratio - 1.0) - log_ratio) * mask_float
                    approximate_kl = approximate_kl.sum() / active_count
                    clip_fraction = (
                        ((ratio - 1.0).abs() > config.clip_coefficient).float() * mask_float
                    ).sum() / active_count
                totals["policy"] += float(policy_loss.detach())
                totals["value"] += float(value_loss.detach())
                totals["short"] += float(short_loss.detach())
                totals["entropy"] += float(entropy_mean.detach())
                totals["kl"] += float(approximate_kl.detach())
                totals["clip"] += float(clip_fraction.detach())
                totals["grad"] += float(grad_norm.detach())
                totals["imitation"] += float(imitation_loss.detach())
                updates += 1
            epochs_completed = epoch + 1
            if stop_early:
                break
        divisor = max(1, updates)
        return PPOUpdateMetrics(
            policy_loss=totals["policy"] / divisor,
            value_loss=totals["value"] / divisor,
            entropy=totals["entropy"] / divisor,
            approximate_kl=totals["kl"] / divisor,
            clip_fraction=totals["clip"] / divisor,
            grad_norm=totals["grad"] / divisor,
            epochs_completed=epochs_completed,
            post_update_kl=self.rollout_kl(buffer, minibatch_size),
            optimizer_steps=updates,
            imitation_loss=totals["imitation"] / divisor,
            short_value_loss=totals["short"] / divisor,
        )

    @torch.no_grad()
    def rollout_kl(self, buffer: RolloutBuffer, minibatch_size: int) -> float:
        total, count = 0.0, 0
        for batch in buffer.minibatches(minibatch_size):
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
            ):
                log_probability, _, _ = self.model.evaluate_actions(
                    batch.observation, batch.raw_actions
                )
            mask = batch.observation["drone_mask"]
            log_ratio = log_probability - batch.old_log_probabilities
            total += float((((log_ratio.exp() - 1) - log_ratio) * mask).sum())
            count += int(mask.sum())
        return total / max(1, count)

    def set_progress(self, completed_steps: int, transition_fraction: float = 1.0) -> float:
        config = self.config
        if not config.anneal_learning_rate:
            learning_rate = config.learning_rate
        else:
            fraction = min(1.0, completed_steps / config.total_env_steps)
            learning_rate = config.learning_rate + fraction * (
                config.final_learning_rate - config.learning_rate
            )
        learning_rate *= config.transition_learning_rate_scale + (
            1.0 - config.transition_learning_rate_scale
        ) * min(1.0, max(0.0, transition_fraction))
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    def state_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])


def action_imitation_loss(
    model: CloudBrainActorCritic, mean: torch.Tensor, target: torch.Tensor,
    mask: torch.Tensor, active_count: torch.Tensor,
) -> torch.Tensor:
    """Periodic heading error and speed errors in comparable physical scales."""
    predicted = model.decode_actions(mean, mask.bool()).float()
    target = target.float()
    heading = 1.0 - torch.cos(predicted[..., 0] - target[..., 0])
    speed = ((predicted[..., 1] - target[..., 1]) / model.config.horizontal_speed_max).square()
    vertical = ((predicted[..., 2] - target[..., 2]) / model.config.vertical_speed_max).square()
    return ((heading + speed + vertical) * mask).sum() / active_count
