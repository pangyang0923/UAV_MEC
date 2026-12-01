"""Request-space SAC and TD3 for the frozen R3 environment."""
from copy import deepcopy
from dataclasses import dataclass
from math import log

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal


@dataclass(frozen=True)
class Batch:
    state: torch.Tensor
    request: torch.Tensor
    reward: torch.Tensor
    next_state: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class Replay:
    """Store the full environment request even when only 18 axes are learned."""
    def __init__(self, capacity, seed):
        self.state = np.empty((capacity, 45), dtype=np.float64)
        self.next_state = np.empty_like(self.state)
        self.request = np.empty((capacity, 24), dtype=np.float64)
        self.reward = np.empty((capacity, 1), dtype=np.float64)
        self.terminated = np.empty((capacity, 1), dtype=bool)
        self.truncated = np.empty((capacity, 1), dtype=bool)
        self.cursor = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, request, reward, next_state, terminated, truncated):
        if np.shape(state) != (45,) or np.shape(next_state) != (45,) or np.shape(request) != (24,):
            raise ValueError("Expected 45-dimensional states and 24-dimensional environment request")
        i = self.cursor
        self.state[i], self.request[i], self.reward[i] = state, request, reward
        self.next_state[i], self.terminated[i], self.truncated[i] = next_state, terminated, truncated
        self.cursor = (i + 1) % len(self.reward)
        self.size = min(self.size + 1, len(self.reward))

    def sample(self, size):
        ids = self.rng.integers(0, self.size, size=size)
        return Batch(*(torch.from_numpy(values[ids]) for values in (
            self.state, self.request, self.reward, self.next_state, self.terminated, self.truncated
        )))


def environment_request(active):
    active = np.asarray(active, dtype=np.float64)
    if active.shape == (18,):
        return np.r_[active, np.zeros(6)]
    if active.shape == (24,):
        return active.copy()
    raise ValueError("Expected 18 or 24 active request coordinates")


def mlp(inputs, widths, outputs):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs)).double()


class Actor(nn.Module):
    def __init__(self, dims, widths, stochastic):
        super().__init__()
        self.dims, self.stochastic = dims, stochastic
        self.net = mlp(45, widths, dims * (2 if stochastic else 1))

    def forward(self, state, deterministic=False):
        output = self.net(state)
        if not self.stochastic:
            return output.tanh(), None
        mean, log_std = output.chunk(2, dim=-1)
        normal = Normal(mean, log_std.clamp(-20, 2).exp())
        latent = mean if deterministic else normal.rsample()
        # Stable log-Jacobian of tanh, including requests near the endpoints.
        jacobian = 2 * (log(2) - latent - F.softplus(-2 * latent))
        log_prob = (normal.log_prob(latent) - jacobian).sum(dim=-1, keepdim=True)
        return latent.tanh(), log_prob


class TwinCritic(nn.Module):
    def __init__(self, dims, widths):
        super().__init__()
        self.q1 = mlp(45 + dims, widths, 1)
        self.q2 = mlp(45 + dims, widths, 1)

    def forward(self, state, request):
        joined = torch.cat((state, request), dim=-1)
        return self.q1(joined), self.q2(joined)


class Learner:
    def __init__(self, algorithm, dims, config):
        if algorithm not in ("sac", "td3") or dims not in (18, 24) or config["gamma"] != 1.0:
            raise ValueError("R3 requires SAC or TD3, 18/24 active axes and gamma=1")
        self.config, self.dims, self.algorithm = config, dims, algorithm
        self.sac = algorithm == "sac"
        self.actor = Actor(dims, config["hidden"], self.sac)
        self.critic = TwinCritic(dims, config["hidden"])
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.target_actor = None if self.sac else deepcopy(self.actor).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config["critic_lr"])
        self.updates = 0
        if self.sac:
            self.log_alpha = nn.Parameter(torch.tensor(log(config["initial_alpha"]), dtype=torch.float64))
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config["alpha_lr"])
            self.target_entropy = -float(dims)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, _ = self.actor(torch.from_numpy(obs), deterministic=deterministic)
        return action.numpy()

    @torch.no_grad()
    def target(self, batch):
        # An external cutoff retains the real successor and still bootstraps.
        result = batch.reward.clone()
        continuing = ~batch.terminated.squeeze(-1)
        if not bool(continuing.any()):
            return result
        nxt = batch.next_state[continuing]
        if self.sac:
            request, log_prob = self.actor(nxt)
        else:
            request, _ = self.target_actor(nxt)
            noise = (torch.randn_like(request) * self.config["target_noise"]).clamp(
                -self.config["noise_clip"], self.config["noise_clip"]
            )
            request = (request + noise).clamp(-1, 1)
        value = torch.minimum(*self.target_critic(nxt, request))
        if self.sac:
            value -= self.log_alpha.exp() * log_prob
        result[continuing] += value
        return result

    @staticmethod
    def optimize(optimizer, loss):
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite optimization loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            for variable in group["params"]:
                if variable.grad is not None and not bool(torch.isfinite(variable.grad).all()):
                    raise FloatingPointError("Non-finite gradient")
        optimizer.step()

    def update(self, batch):
        self.updates += 1
        target = self.target(batch)
        q1, q2 = self.critic(batch.state, batch.request[:, :self.dims])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.optimize(self.critic_opt, critic_loss)
        metrics = {"critic_loss": float(critic_loss.detach())}
        if self.sac or self.updates % self.config["policy_delay"] == 0:
            self.critic.requires_grad_(False)
            try:
                request, log_prob = self.actor(batch.state)
                q1, q2 = self.critic(batch.state, request)
                if self.sac:
                    actor_loss = (self.log_alpha.detach().exp() * log_prob - torch.minimum(q1, q2)).mean()
                else:
                    actor_loss = -q1.mean()
                self.optimize(self.actor_opt, actor_loss)
            finally:
                self.critic.requires_grad_(True)
            metrics["actor_loss"] = float(actor_loss.detach())
            if self.sac:
                alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
                self.optimize(self.alpha_opt, alpha_loss)
                metrics.update(alpha_loss=float(alpha_loss.detach()), alpha=float(self.log_alpha.detach().exp()),
                               entropy=float(-log_prob.detach().mean()))
            self.polyak(self.critic, self.target_critic)
            if not self.sac:
                self.polyak(self.actor, self.target_actor)
        for model in (self.actor, self.critic, self.target_actor, self.target_critic):
            if model is not None and not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise FloatingPointError("Non-finite network parameter")
        if self.sac and not bool(torch.isfinite(self.log_alpha.exp())):
            raise FloatingPointError("Non-finite entropy temperature")
        return metrics

    @torch.no_grad()
    def polyak(self, source, target):
        for p, p_target in zip(source.parameters(), target.parameters()):
            p_target.lerp_(p, self.config["tau"])
