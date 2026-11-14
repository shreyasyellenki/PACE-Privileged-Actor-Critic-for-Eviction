"""PPO for cache eviction: rollout buffer, advantages, and the PPOAgent.

One PPO iteration:
    obs, ep_stats = agent.collect_rollout(venv, obs)   # T steps x N envs into agent.buffer
    stats = agent.update()                             # advantages + clipped PPO epochs

Discounting follows the env, not a fixed gamma: each step k has its own discount_k = gamma ** dt_k
(dt_k = requests until the next miss). Episodes only end by truncation; on a truncated step the
bootstrap value is V(info["final_obs"]), never V of the next episode's first obs.

Reward scale: raw returns are about -miss_rate / (1 - gamma) (~ -2000). Rewards are multiplied by
reward_scale = 1 - gamma before computing advantages, so returns and critic values sit around -0.5
at every cache size, for every critic.

Batch dicts (from RolloutBuffer.minibatches / sample) have these keys, flattened over [T, N]:
    "actor"     [B, C, ACTOR_DIM] float32
    "priv"      [B, C, PRIV_DIM]  float32   (only if the buffer stores priv)
    "action"    [B] int64
    "logp"      [B] float32   log-prob of the action under the rollout policy
    "value"     [B] float32   critic value at collection time (scaled units)
    "advantage" [B] float32
    "return"    [B] float32   advantage + value (critic regression target)
"""
from typing import Callable, Iterator

import numpy as np
import torch

from sim.cache_env import ACTOR_DIM, DEFAULT_GAMMA, PRIV_DIM, CacheEnv, VecCacheEnv
from agent.networks import Actor, Critic, make_critic

BATCH_KEYS = ("actor", "priv", "action", "logp", "value", "advantage", "return")


class RolloutBuffer:
    """One on-policy rollout, preallocated as [T, N, ...] tensors (overwritten every iteration).

    Per step t (all N envs at once) the agent calls add(t, ...). Stored tensors:
        actor [T, N, C, ACTOR_DIM], priv [T, N, C, PRIV_DIM] (only if store_priv),
        action [T, N] int64, logp / value / reward / discount / next_value [T, N] float32,
        trunc [T, N] bool
    compute_advantages fills advantage / ret [T, N].

    next_value[t, i] = critic value of the obs that follows step t in env i:
        V(info["final_obs"]) if env i truncated at step t, else V(obs at t+1).
    """

    def __init__(self, n_steps: int, n_envs: int, cache_size: int, store_priv: bool,
                 device: str | torch.device = "cpu"):
        self.n_steps, self.n_envs, self.cache_size = n_steps, n_envs, cache_size
        self.store_priv = store_priv
        self.device = torch.device(device)
        raise NotImplementedError

    def add(self, t: int, actor: torch.Tensor, priv: torch.Tensor | None, action: torch.Tensor,
            logp: torch.Tensor, value: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
            trunc: torch.Tensor, next_value: torch.Tensor) -> None:
        """Write step t for all N envs (each argument has leading dim N). priv is ignored unless
        store_priv."""
        raise NotImplementedError

    def flat(self) -> dict[str, torch.Tensor]:
        """All T * N samples as a batch dict (see module docstring for keys)."""
        raise NotImplementedError

    def minibatches(self, size: int, generator: torch.Generator | None = None) -> Iterator[dict[str, torch.Tensor]]:
        """Shuffled minibatches covering every sample exactly once (last one may be smaller)."""
        raise NotImplementedError

    def sample(self, size: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """Random batch of `size` samples without replacement (used for gradient variance)."""
        raise NotImplementedError


def compute_advantages(buf: RolloutBuffer, lam: float, reward_scale: float = 1.0) -> None:
    """Fill buf.advantage and buf.ret, per env, backwards in time:

        r_t     = reward_scale * reward_t
        delta_t = r_t + discount_t * next_value_t - value_t
        gae_t   = delta_t + discount_t * lam * (1 - trunc_t) * gae_{t+1}     (gae_T = 0)
        ret_t   = gae_t + value_t

    With lam = 1, gae_t = G_t - V(s_t) (Monte Carlo return, bootstrapped only at truncation or the
    end of the rollout), so the critic acts purely as a baseline.
    """
    raise NotImplementedError


class PPOAgent:
    """Actor + one critic (picked by name from agent.networks.CRITICS) + their optimizers.

    cfg is the dict from agent.config.load_config(). The actor and critic are separate networks with
    separate Adam optimizers (no shared trunk, so priv can never reach the actor).
    """

    def __init__(self, cache_size: int, critic_name: str, cfg: dict, device: str | torch.device = "cpu",
                 gamma: float = DEFAULT_GAMMA):
        self.cache_size = cache_size
        self.critic_name = critic_name
        self.cfg = cfg
        self.device = torch.device(device)
        self.gamma = gamma
        self.reward_scale = 1 - gamma
        self.actor: Actor
        self.critic: Critic
        self.buffer: RolloutBuffer
        raise NotImplementedError

    # ------------------------------------------------------------------ acting

    def obs_to_tensors(self, obs: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Env obs dict ([N, C, F] numpy) -> (actor, priv or None) tensors on device.
        priv is None unless the critic uses it."""
        raise NotImplementedError

    def critic_inputs(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(actor_obs, priv_obs or None) for the critic. The ONLY place that decides whether the
        critic sees priv."""
        raise NotImplementedError

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """Sample one action per env. Returns {"action" [N] int64, "logp" [N], "value" [N]}."""
        raise NotImplementedError

    @torch.no_grad()
    def value(self, obs: dict[str, np.ndarray]) -> torch.Tensor:
        """Critic value [N] (scaled units) of a batch of env observations."""
        raise NotImplementedError

    def collect_rollout(self, venv: VecCacheEnv, obs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[dict]]:
        """Run T = buffer.n_steps steps in all envs, filling self.buffer.
        Returns (obs to continue from, list of info["episode"] dicts of episodes that ended)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ learning

    def update(self) -> dict[str, float]:
        """compute_advantages, then `epochs` passes of shuffled minibatches:
            actor:  clipped surrogate + entropy_coef * entropy / log(C)   (advantages normalized per minibatch)
            critic: MSE(value, return)
        Returns averaged {"policy_loss", "value_loss", "entropy", "kl", "clipfrac"}.
        After it returns, buffer.value / buffer.ret hold this rollout's values and returns (for
        explained variance)."""
        raise NotImplementedError

    def policy_gradient(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Flat gradient of -(advantage * logp(action)).mean() w.r.t. actor parameters at the current
        weights. Does not change any weights or touch the critic. Used for gradient variance (H1)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ evaluation / checkpoints

    def as_policy(self) -> Callable[[CacheEnv], int]:
        """Greedy baseline-style policy(env) -> slot (argmax logits on env.observe()["actor"]).
        Works with sim.policies.evaluate / run_episode."""
        raise NotImplementedError

    def state_dict(self) -> dict:
        """Actor, critic, both optimizers, critic_name, cache_size."""
        raise NotImplementedError

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError
