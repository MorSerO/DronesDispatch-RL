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
    agent_value_loss: float = 0.0
    cost_value_loss: float = 0.0
    mean_safety_cost: float = 0.0
    lagrange_multiplier: float = 0.0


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
        if config.adaptive_kl_learning_rate:
            # Critic heads keep the scheduled rate; only the actor and shared backbone use
            # the KL-adaptive scale, so value fitting does not stall when the policy rate
            # must be tiny to respect the trust region.
            critic_ids = {id(parameter) for parameter in model.critic_parameters()}
            actor = [p for p in model.parameters() if id(p) not in critic_ids]
            critic = [p for p in model.parameters() if id(p) in critic_ids]
            parameter_groups: list[dict[str, object]] = [
                {"params": actor, "role": "actor"},
                {"params": critic, "role": "critic"},
            ]
        else:
            parameter_groups = [{"params": list(model.parameters()), "role": "all"}]
        self.optimizer = torch.optim.AdamW(
            parameter_groups, lr=config.learning_rate, eps=1e-5, weight_decay=0.0
        )
        self.amp_enabled = config.mixed_precision and device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
        scaler_enabled = self.amp_enabled and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        self.lagrange_multiplier = (
            float(config.lagrange_multiplier_init) if config.cost_constraint_enabled else 0.0
        )
        self.learning_rate_scale = (
            float(config.adaptive_lr_initial_scale) if config.adaptive_kl_learning_rate else 1.0
        )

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
        self.model.invalidate_map_cache()
        return total_loss / updates

    def pretrain_value(self, buffer: RolloutBuffer, minibatch_size: int) -> PPOUpdateMetrics:
        """Fit only the critic head(s), leaving the policy and shared representation intact."""
        if buffer.position != buffer.rollout_steps:
            raise ValueError("critic pretraining requires a complete rollout")
        self.model.eval()
        losses, gradients, short_losses, agent_losses, cost_losses = [], [], [], [], []
        critic_params = self.model.critic_parameters()
        for _epoch in range(self.config.critic_pretrain_epochs):
            for batch in buffer.minibatches(minibatch_size):
                mask_float = batch.observation["drone_mask"].to(torch.float32)
                active_count = mask_float.sum().clamp_min(1.0)
                with torch.autocast(
                    self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                ):
                    _, values, agent_values, cost_values = self.model.forward_extended(
                        batch.observation, detach_value_features=True
                    )
                    short_loss = short_value_loss(values, batch)
                    primary = 0.5 * (values[:, 0].float() - batch.returns).square().mean()
                    agent_loss = values.new_zeros(())
                    if agent_values is not None and batch.agent_returns is not None:
                        err = (agent_values.float() - batch.agent_returns).square()
                        agent_loss = 0.5 * (err * mask_float).sum() / active_count
                    cost_loss = values.new_zeros(())
                    if cost_values is not None and batch.cost_returns is not None:
                        cost_loss = 0.5 * (cost_values.float() - batch.cost_returns).square().mean()
                    loss = (
                        primary
                        + self.config.auxiliary_coefficient * short_loss
                        + self.config.agent_value_loss_coefficient * agent_loss
                        + self.config.cost_value_loss_coefficient * cost_loss
                    )
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                gradient = torch.nn.utils.clip_grad_norm_(critic_params, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                losses.append(float(primary.detach()))
                short_losses.append(float(short_loss.detach()))
                agent_losses.append(float(agent_loss.detach()))
                cost_losses.append(float(cost_loss.detach()))
                gradients.append(float(gradient))
        self.model.invalidate_map_cache()
        return PPOUpdateMetrics(
            0.0,
            sum(losses) / len(losses),
            0.0,
            0.0,
            0.0,
            sum(gradients) / len(gradients),
            self.config.critic_pretrain_epochs,
            optimizer_steps=len(losses),
            short_value_loss=sum(short_losses) / len(short_losses),
            agent_value_loss=sum(agent_losses) / len(agent_losses),
            cost_value_loss=sum(cost_losses) / len(cost_losses),
            lagrange_multiplier=self.lagrange_multiplier,
        )

    def update(
        self,
        buffer: RolloutBuffer,
        minibatch_size: int,
        *,
        imitation_coefficient: float = 0.0,
        observed_episode_cost: float | None = None,
    ) -> PPOUpdateMetrics:
        config = self.config
        if buffer.position != buffer.rollout_steps:
            raise ValueError("PPO requires a complete rollout")
        # Match rollout mode even when a nonzero dropout was configured.
        self.model.eval()
        if imitation_coefficient and not buffer.has_teacher_actions:
            raise ValueError("PPO imitation requires teacher labels for every rollout state")
        hybrid = config.credit_assignment_mode == "hybrid"
        if hybrid and not (self.model.config.per_agent_critic and buffer.per_agent):
            raise ValueError("hybrid PPO requires per_agent_critic model and per_agent buffer")
        constrained = config.cost_constraint_enabled
        if constrained and not buffer.track_cost:
            raise ValueError("cost_constraint_enabled requires buffer with track_cost=True")
        totals = {
            "policy": 0.0,
            "value": 0.0,
            "short": 0.0,
            "agent_value": 0.0,
            "cost_value": 0.0,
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
            if hybrid:
                assert buffer.agent_advantages is not None
                valid_mask = buffer.drone_mask.unsqueeze(0).expand_as(buffer.agent_advantages)
                if valid_mask.any().item():
                    valid_vals = buffer.agent_advantages[valid_mask]
                    mean_a = valid_vals.mean()
                    std_a = valid_vals.std(unbiased=False)
                    buffer.agent_advantages.copy_(
                        torch.where(
                            valid_mask,
                            (buffer.agent_advantages - mean_a) / (std_a + 1e-8),
                            torch.zeros_like(buffer.agent_advantages),
                        )
                    )
                else:
                    buffer.agent_advantages.zero_()
            if constrained:
                assert buffer.cost_advantages is not None
                c_adv = buffer.cost_advantages
                c_std = c_adv.std(unbiased=False)
                if float(c_std) > 1e-8:
                    buffer.cost_advantages.copy_((c_adv - c_adv.mean()) / (c_std + 1e-8))
                else:
                    buffer.cost_advantages.copy_(c_adv - c_adv.mean())
        elif constrained:
            assert buffer.cost_advantages is not None
            buffer.cost_advantages.copy_(buffer.cost_advantages - buffer.cost_advantages.mean())

        lam = self.lagrange_multiplier if constrained else 0.0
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
                    mean, values, new_agent_values, new_cost_value = self.model.forward_extended(
                        batch.observation,
                        value_gradient_scale=config.critic_backbone_gradient_scale,
                    )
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
                    if float(approximate_kl.detach()) > (
                        config.target_kl * config.kl_early_stop_multiplier
                    ):
                        stop_early = True
                        break
                    if hybrid:
                        assert batch.agent_advantages is not None
                        policy_advantage = (
                            config.team_advantage_weight * batch.advantages[:, None]
                            + config.agent_advantage_weight * batch.agent_advantages
                        ) * mask_float
                    else:
                        policy_advantage = batch.advantages[:, None]
                    if constrained and batch.cost_advantages is not None:
                        policy_advantage = (
                            policy_advantage - lam * batch.cost_advantages[:, None]
                        ) / (1.0 + lam)
                    unclipped = -policy_advantage * ratio
                    clipped = -policy_advantage * ratio.clamp(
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

                    agent_value_loss = mean.new_zeros(())
                    if hybrid:
                        assert new_agent_values is not None
                        assert batch.old_agent_values is not None
                        assert batch.agent_returns is not None
                        av_delta = new_agent_values - batch.old_agent_values
                        clipped_av = batch.old_agent_values + av_delta.clamp(
                            -config.value_clip_coefficient,
                            config.value_clip_coefficient,
                        )
                        av_unclipped = (new_agent_values - batch.agent_returns).square()
                        av_clipped = (clipped_av - batch.agent_returns).square()
                        agent_value_loss = (
                            0.5
                            * (torch.maximum(av_unclipped, av_clipped) * mask_float).sum()
                            / active_count
                        )

                    cost_value_loss = mean.new_zeros(())
                    if (
                        constrained
                        and self.model.config.cost_critic
                        and new_cost_value is not None
                        and batch.old_cost_values is not None
                        and batch.cost_returns is not None
                    ):
                        cv_delta = new_cost_value - batch.old_cost_values
                        clipped_cv = batch.old_cost_values + cv_delta.clamp(
                            -config.value_clip_coefficient,
                            config.value_clip_coefficient,
                        )
                        cv_unclipped = (new_cost_value - batch.cost_returns).square()
                        cv_clipped = (clipped_cv - batch.cost_returns).square()
                        cost_value_loss = (
                            0.5 * torch.maximum(cv_unclipped, cv_clipped).mean()
                        )

                    imitation_loss = mean.new_zeros(())
                    if imitation_coefficient:
                        imitation_loss = action_imitation_loss(
                            self.model, mean, batch.teacher_actions, mask_float, active_count
                        )
                    agent_v_term = (
                        config.agent_value_loss_coefficient * agent_value_loss if hybrid else 0.0
                    )
                    cost_v_term = (
                        config.cost_value_loss_coefficient * cost_value_loss
                        if constrained and self.model.config.cost_critic
                        else 0.0
                    )
                    loss = (
                        policy_loss
                        + config.value_loss_coefficient * value_loss
                        + config.auxiliary_coefficient * short_loss
                        + agent_v_term
                        + cost_v_term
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
                totals["agent_value"] += float(agent_value_loss.detach())
                totals["cost_value"] += float(cost_value_loss.detach())
                totals["entropy"] += float(entropy_mean.detach())
                totals["kl"] += float(approximate_kl.detach())
                totals["clip"] += float(clip_fraction.detach())
                totals["grad"] += float(grad_norm.detach())
                totals["imitation"] += float(imitation_loss.detach())
                updates += 1
            epochs_completed = epoch + 1
            if stop_early:
                break

        self.model.invalidate_map_cache()
        mean_safety_cost = 0.0
        if constrained and buffer.costs is not None:
            mean_safety_cost = (
                float(observed_episode_cost)
                if observed_episode_cost is not None
                else float(buffer.costs.sum(dim=0).mean().item())
            )
            updated_lam = self.lagrange_multiplier + config.lagrange_learning_rate * (
                mean_safety_cost - config.cost_limit
            )
            self.lagrange_multiplier = min(
                config.lagrange_multiplier_max, max(0.0, float(updated_lam))
            )

        divisor = max(1, updates)
        post_update_kl = self.rollout_kl(buffer, minibatch_size)
        self._adapt_learning_rate(post_update_kl, stopped_early=stop_early)
        return PPOUpdateMetrics(
            policy_loss=totals["policy"] / divisor,
            value_loss=totals["value"] / divisor,
            entropy=totals["entropy"] / divisor,
            approximate_kl=totals["kl"] / divisor,
            clip_fraction=totals["clip"] / divisor,
            grad_norm=totals["grad"] / divisor,
            epochs_completed=epochs_completed,
            post_update_kl=post_update_kl,
            optimizer_steps=updates,
            imitation_loss=totals["imitation"] / divisor,
            short_value_loss=totals["short"] / divisor,
            agent_value_loss=totals["agent_value"] / divisor,
            cost_value_loss=totals["cost_value"] / divisor,
            mean_safety_cost=mean_safety_cost,
            lagrange_multiplier=self.lagrange_multiplier,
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

    def _adapt_learning_rate(self, post_update_kl: float, *, stopped_early: bool = False) -> None:
        """Shrink or grow the learning-rate scale from the whole-batch post-update KL.

        An update cut short by the per-minibatch KL check also shrinks the scale, so the
        rate settles where every epoch and minibatch of the rollout fits in the KL budget.
        """
        config = self.config
        if not config.adaptive_kl_learning_rate:
            return
        if stopped_early or post_update_kl > 2.0 * config.target_kl:
            self.learning_rate_scale /= config.adaptive_lr_factor
        elif post_update_kl < 0.5 * config.target_kl:
            self.learning_rate_scale *= config.adaptive_lr_factor
        self.learning_rate_scale = min(
            config.adaptive_lr_max_scale,
            max(config.adaptive_lr_min_scale, self.learning_rate_scale),
        )

    def set_progress(
        self, completed_steps: int, transition_fraction: float = 1.0, *, adaptive: bool = True
    ) -> float:
        """Set the scheduled learning rate; `adaptive=False` ignores the KL-adaptive scale."""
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
        actor_rate = learning_rate * self.learning_rate_scale if adaptive else learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate if group.get("role") == "critic" else actor_rate
        return actor_rate

    def state_dict(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "lagrange_multiplier": self.lagrange_multiplier,
            "learning_rate_scale": self.learning_rate_scale,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        saved_groups = len(state["optimizer"]["param_groups"])  # type: ignore[index]
        if saved_groups == len(self.optimizer.param_groups):
            self.optimizer.load_state_dict(state["optimizer"])
        else:
            print(
                f"warning: checkpoint optimizer has {saved_groups} parameter group(s), "
                f"current has {len(self.optimizer.param_groups)}; Adam moments restart"
            )
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        if "lagrange_multiplier" in state:
            self.lagrange_multiplier = float(state["lagrange_multiplier"])
        if "learning_rate_scale" in state and self.config.adaptive_kl_learning_rate:
            self.learning_rate_scale = float(state["learning_rate_scale"])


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
