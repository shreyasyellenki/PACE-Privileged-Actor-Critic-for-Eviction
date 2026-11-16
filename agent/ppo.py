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

Two critic jobs, chosen per run by the arm name (ARMS):
    baseline:   subtracted from the return,  A_t = R_t - V_base(s_t)   (reduces gradient noise; H1)
    bootstrap:  fills in the return after the rollout ends,  R_t = rewards + discount * V_boot(s_end)
    "standard"   standard critic does both jobs
    "privileged" privileged critic does both jobs
    "mixed"      privileged critic = baseline, standard critic = bootstrap. The future guess inside
                 R_t is then past-only, so any gain over "standard" comes from the baseline alone.
    "reverse"    standard critic = baseline, privileged critic = bootstrap: the opposite split, so
                 any gain over "standard" comes from the better bootstrap alone.
With two critics ("mixed", "reverse") both are trained on the SAME target R_t (built with the bootstrap
critic), so the baseline critic never feeds into what the actor learns from except by subtraction.

Batch dicts (from RolloutBuffer.minibatches / sample) have these keys, flattened over [T, N]:
    "actor"     [B, C, ACTOR_DIM] float32
    "priv"      [B, C, PRIV_DIM]  float32   (only if the buffer stores priv)
    "action"    [B] int64
    "logp"      [B] float32   log-prob of the action under the rollout policy
    "value"     [B] float32   baseline critic value at collection time (scaled units)
    "advantage" [B] float32   return - value
    "return"    [B] float32   R_t, built with the bootstrap critic (regression target for every critic)
"""
from typing import Callable, Iterator

import numpy as np
import torch

from sim.cache_env import ACTOR_DIM, DEFAULT_GAMMA, PRIV_DIM, CacheEnv, VecCacheEnv
from agent.networks import CRITICS, Actor, Critic, make_critic

BATCH_KEYS = ("actor", "priv", "action", "logp", "value", "advantage", "return")

# Experiment arms: name -> (baseline critic, bootstrap critic), both names from agent.networks.CRITICS.
ARMS: dict[str, tuple[str, str]] = {
    "standard": ("standard", "standard"),
    "privileged": ("privileged", "privileged"),
    "mixed": ("privileged", "standard"),      # privileged baseline only: the variance effect (H1)
    "reverse": ("standard", "privileged"),    # privileged bootstrap only: the better-guess effect
}


def arm_roles(name: str) -> tuple[str, str]:
    """(baseline critic, bootstrap critic) for an arm. A registered critic name that is not an arm
    does both jobs. Raises ValueError listing valid names."""
    if name in ARMS:
        return ARMS[name]
    if name in CRITICS:
        return name, name
    raise ValueError(f"unknown arm {name!r}; choose from {sorted(set(ARMS) | set(CRITICS))}")


class RolloutBuffer:
    """One on-policy rollout, preallocated as [T, N, ...] tensors (overwritten every iteration).

    Per step t (all N envs at once) the agent calls add(t, ...). Stored tensors:
        actor [T, N, C, ACTOR_DIM], priv [T, N, C, PRIV_DIM] (only if store_priv),
        action [T, N] int64, logp / value / reward / discount / next_value [T, N] float32,
        trunc [T, N] bool
    compute_advantages fills advantage / ret [T, N].

    value[t]      = BASELINE critic value of the obs at step t (subtracted in the advantage).
    boot_value[t] = BOOTSTRAP critic value of the obs at step t. add() sets it equal to value; the
                    agent overwrites it when the arm uses a separate bootstrap critic ("mixed", "reverse").
    next_value[t, i] = bootstrap critic value of the obs that follows step t in env i:
        V(info["final_obs"]) if env i truncated at step t, else V(obs at t+1).
    """

    def __init__(self, n_steps: int, n_envs: int, cache_size: int, store_priv: bool,
                 device: str | torch.device = "cpu"):
        self.n_steps, self.n_envs, self.cache_size = n_steps, n_envs, cache_size
        self.store_priv = store_priv
        self.device = torch.device(device)
        T, N, C, dev = n_steps, n_envs, cache_size, self.device
        f32 = dict(dtype=torch.float32, device=dev)
        self.actor = torch.zeros(T, N, C, ACTOR_DIM, **f32)
        self.priv = torch.zeros(T, N, C, PRIV_DIM, **f32) if store_priv else None
        self.action = torch.zeros(T, N, dtype=torch.int64, device=dev)
        (self.logp, self.value, self.boot_value, self.reward, self.discount, self.next_value,
         self.advantage, self.ret) = (torch.zeros(T, N, **f32) for _ in range(8))
        self.trunc = torch.zeros(T, N, dtype=torch.bool, device=dev)

    def add(self, t: int, actor: torch.Tensor, priv: torch.Tensor | None, action: torch.Tensor,
            logp: torch.Tensor, value: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
            trunc: torch.Tensor, next_value: torch.Tensor) -> None:
        """Write step t for all N envs (each argument has leading dim N). priv is ignored unless
        store_priv."""
        self.actor[t] = torch.as_tensor(actor)
        if self.store_priv:
            self.priv[t] = torch.as_tensor(priv)
        self.action[t] = torch.as_tensor(action)
        self.logp[t] = torch.as_tensor(logp)
        self.value[t] = torch.as_tensor(value)
        self.boot_value[t] = self.value[t]
        self.reward[t] = torch.as_tensor(reward)
        self.discount[t] = torch.as_tensor(discount)
        self.trunc[t] = torch.as_tensor(trunc)
        self.next_value[t] = torch.as_tensor(next_value)

    def flat(self) -> dict[str, torch.Tensor]:
        """All T * N samples as a batch dict (see module docstring for keys)."""
        tn = self.n_steps * self.n_envs
        d = {"actor": self.actor.reshape(tn, self.cache_size, ACTOR_DIM)}
        if self.store_priv:
            d["priv"] = self.priv.reshape(tn, self.cache_size, PRIV_DIM)
        d.update(action=self.action.reshape(tn), logp=self.logp.reshape(tn), value=self.value.reshape(tn),
                 advantage=self.advantage.reshape(tn))
        d["return"] = self.ret.reshape(tn)
        return d

    def minibatches(self, size: int, generator: torch.Generator | None = None) -> Iterator[dict[str, torch.Tensor]]:
        """Shuffled minibatches covering every sample exactly once (last one may be smaller)."""
        flat = self.flat()
        perm = torch.randperm(self.n_steps * self.n_envs, generator=generator).to(self.device)
        for idx in perm.split(size):
            yield {k: v[idx] for k, v in flat.items()}

    def sample(self, size: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """Random batch of `size` samples without replacement (used for gradient variance)."""
        tn = self.n_steps * self.n_envs
        if size > tn:
            raise ValueError(f"sample size {size} > buffer size {tn}")
        idx = torch.randperm(tn, generator=generator)[:size].to(self.device)
        return {k: v[idx] for k, v in self.flat().items()}


def compute_advantages(buf: RolloutBuffer, lam: float, reward_scale: float = 1.0) -> None:
    """Fill buf.ret (with the BOOTSTRAP critic) and buf.advantage (minus the BASELINE critic), per env,
    backwards in time:

        r_t     = reward_scale * reward_t
        delta_t = r_t + discount_t * next_value_t - boot_value_t
        gae_t   = delta_t + discount_t * lam * (1 - trunc_t) * gae_{t+1}     (gae_T = 0)
        ret_t   = gae_t + boot_value_t           (only the bootstrap critic appears in the return)
        adv_t   = ret_t - value_t                (only the baseline critic appears here)

    When one critic does both jobs (boot_value == value), adv_t = gae_t as in plain GAE.
    With lam = 1, ret_t is the Monte Carlo return, bootstrapped at truncation and at the end of the
    rollout (the bootstrap still carries most of the target; see bootstrap_weight in scripts/train.py).
    """
    r = reward_scale * buf.reward
    delta = r + buf.discount * buf.next_value - buf.boot_value
    carry = buf.discount * lam * (~buf.trunc).float()
    gae = torch.zeros(buf.n_envs, dtype=torch.float32, device=buf.device)
    for t in reversed(range(buf.n_steps)):
        gae = delta[t] + carry[t] * gae
        buf.advantage[t] = gae
    buf.ret.copy_(buf.advantage + buf.boot_value)
    # adv = ret - value, written as gae + (boot_value - value) so that with one critic the correction is
    # exactly 0 and the numbers are bit-identical to plain GAE
    buf.advantage.add_(buf.boot_value - buf.value)


class ValueNormalizer:
    """Running mean / std of the critic's return targets (value normalization, as in PopArt).

    Returns vary very little between states (std ~0.008 around a mean ~ -0.6 in scaled units), so a
    critic predicting them directly needs ~1% precision. With value normalization the critic predicts
    z = (G - mean) / std, which varies by about +-1, and every value PPO uses is V = mean + std * z.

    update(returns) moves the statistics toward this rollout's (exponential moving average with
    weight `rate`; the first call sets them directly) and returns the old (mean, std), so the agent
    can rescale the critic's last layer and keep its outputs in real units unchanged.
    """

    def __init__(self, rate: float = 0.1, eps: float = 1e-6, device: str | torch.device = "cpu"):
        if not 0 < rate <= 1:
            raise ValueError(f"value_norm_rate must be in (0, 1], got {rate}")
        self.rate, self.eps = rate, eps
        f64 = dict(dtype=torch.float64, device=device)
        self.mean, self.sq_mean = torch.zeros((), **f64), torch.ones((), **f64)   # start: mean 0, std 1
        self.initialized = False

    @property
    def std(self) -> torch.Tensor:
        return (self.sq_mean - self.mean ** 2).clamp(min=self.eps ** 2).sqrt()

    def update(self, returns: torch.Tensor) -> tuple[float, float]:
        """Fold in a batch of return targets; returns the (mean, std) from before the update."""
        old = (self.mean.item(), self.std.item())
        x = returns.detach().double().flatten()
        m, sq = x.mean(), (x ** 2).mean()
        w = 1.0 if not self.initialized else self.rate
        self.mean = (1 - w) * self.mean + w * m
        self.sq_mean = (1 - w) * self.sq_mean + w * sq
        self.initialized = True
        return old

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x.double() - self.mean) / self.std).to(x.dtype)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z.double() * self.std + self.mean).to(z.dtype)

    def state_dict(self) -> dict:
        return {"mean": self.mean.item(), "sq_mean": self.sq_mean.item(), "initialized": self.initialized,
                "rate": self.rate}

    def load_state_dict(self, state: dict) -> None:
        self.mean.fill_(state["mean"])
        self.sq_mean.fill_(state["sq_mean"])
        self.initialized, self.rate = state["initialized"], state["rate"]


@torch.no_grad()
def preserve_outputs(layer: torch.nn.Linear, old: tuple[float, float], new: tuple[float, float]) -> None:
    """Rescale the critic's last layer after the statistics change from old = (mean, std) to new, so
    mean_new + std_new * z_new == mean_old + std_old * z_old for every input (PopArt's "preserve
    outputs"):  W <- W * std_old / std_new,   b <- (std_old * b + mean_old - mean_new) / std_new."""
    (m0, s0), (m1, s1) = old, new
    layer.weight.mul_(s0 / s1)
    layer.bias.mul_(s0).add_(m0 - m1).div_(s1)


class PPOAgent:
    """Actor + the critic(s) of one arm (see ARMS) + their optimizers.

    critic_name is an arm name ("standard", "privileged", "mixed", "reverse"; any registered critic name also
    works and does both jobs). cfg is the dict from agent.config.load_config().
        self.critic       baseline critic (subtracted in the advantage)
        self.boot_critic  bootstrap critic (inside the return). The SAME object as self.critic unless
                          the arm is "mixed" or "reverse"; then a second network with its own optimizer.
    The actor and critics are separate networks with separate Adam optimizers (no shared trunk, so
    priv can never reach the actor).
    """

    def __init__(self, cache_size: int, critic_name: str, cfg: dict, device: str | torch.device = "cpu",
                 gamma: float = DEFAULT_GAMMA):
        self.cache_size = cache_size
        self.critic_name = critic_name
        self.cfg = cfg
        self.device = torch.device(device)
        self.gamma = gamma
        self.reward_scale = 1 - gamma
        hidden, p = cfg["model"]["hidden"], cfg["ppo"]
        base_name, boot_name = arm_roles(critic_name)
        self.actor: Actor = Actor(hidden).to(self.device)
        self.critic: Critic = make_critic(base_name, hidden).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=p["actor_lr"], eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=p["critic_lr"], eps=1e-5)
        if boot_name == base_name:
            self.boot_critic, self.boot_critic_opt = self.critic, self.critic_opt
        else:
            self.boot_critic = make_critic(boot_name, hidden).to(self.device)
            self.boot_critic_opt = torch.optim.Adam(self.boot_critic.parameters(), lr=p["critic_lr"], eps=1e-5)
        self.uses_priv = self.critic.uses_priv or self.boot_critic.uses_priv
        # value normalization (fix for near-constant returns); off for configs/checkpoints without the key.
        # Shared by both critics in two-critic arms: they regress the same target.
        self.value_norm: ValueNormalizer | None = (
            ValueNormalizer(p.get("value_norm_rate", 0.1), device=self.device) if p.get("value_norm", False) else None)
        n_envs = cfg["n_envs"]
        self.buffer: RolloutBuffer = RolloutBuffer(p["rollout_decisions"] // n_envs, n_envs, cache_size,
                                                   self.uses_priv, self.device)

    @property
    def separate_boot(self) -> bool:
        """True if a second network does the bootstrap job (arms "mixed" and "reverse")."""
        return self.boot_critic is not self.critic

    def _critic_slots(self) -> list[tuple[str, Critic, torch.optim.Optimizer]]:
        """[(stats suffix, critic, optimizer)] for every distinct critic to train."""
        slots = [("", self.critic, self.critic_opt)]
        if self.separate_boot:
            slots.append(("_boot", self.boot_critic, self.boot_critic_opt))
        return slots

    # ------------------------------------------------------------------ acting

    def obs_to_tensors(self, obs: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Env obs dict ([N, C, F] numpy) -> (actor, priv or None) tensors on device.
        priv is None unless some critic of this arm uses it."""
        actor = torch.as_tensor(obs["actor"], device=self.device)
        priv = torch.as_tensor(obs["priv"], device=self.device) if self.uses_priv else None
        return actor, priv

    def critic_inputs(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(actor_obs, priv_obs or None) for the baseline critic."""
        return self._inputs(self.critic, batch["actor"], batch.get("priv"))

    @staticmethod
    def _inputs(critic: Critic, actor: torch.Tensor, priv: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The ONLY place that decides whether a critic sees priv."""
        return actor, (priv if critic.uses_priv else None)

    def _critic_value(self, actor: torch.Tensor, priv: torch.Tensor | None, critic: Critic | None = None) -> torch.Tensor:
        """A critic's value (default: baseline) in real (scaled return) units: the raw output, or
        mean + std * z with value_norm."""
        critic = self.critic if critic is None else critic
        out = critic(*self._inputs(critic, actor, priv))
        return out if self.value_norm is None else self.value_norm.denormalize(out)

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        """Sample one action per env. Returns {"action" [N] int64, "logp" [N], "value" [N] (baseline),
        "boot_value" [N] (bootstrap critic; equal to value unless the arm has two critics)}."""
        actor, priv = self.obs_to_tensors(obs)
        dist = self.actor.dist(actor)
        action = dist.sample()
        value = self._critic_value(actor, priv)
        boot = self._critic_value(actor, priv, self.boot_critic) if self.separate_boot else value
        return {"action": action, "logp": dist.log_prob(action), "value": value, "boot_value": boot}

    @torch.no_grad()
    def value(self, obs: dict[str, np.ndarray]) -> torch.Tensor:
        """BOOTSTRAP critic value [N] (scaled units, also with value_norm) of a batch of env
        observations: what fills in the return after a rollout or truncation. Same as the baseline
        critic's value unless the arm has two critics."""
        return self._critic_value(*self.obs_to_tensors(obs), critic=self.boot_critic)

    def collect_rollout(self, venv: VecCacheEnv, obs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[dict]]:
        """Run T = buffer.n_steps steps in all envs, filling self.buffer.
        Returns (obs to continue from, list of info["episode"] dicts of episodes that ended)."""
        buf, episodes = self.buffer, []
        for t in range(buf.n_steps):
            out = self.act(obs)
            next_obs, reward, _, trunc, infos = venv.step(out["action"].cpu().numpy())
            final_value = torch.zeros(venv.n_envs, device=self.device)
            done = np.flatnonzero(trunc)
            if len(done):
                final = {k: np.stack([infos[i]["final_obs"][k] for i in done]) for k in ("actor", "priv")}
                final_value[torch.as_tensor(done, device=self.device)] = self.value(final)
                episodes += [infos[i]["episode"] for i in done]
            discount = np.array([info["discount"] for info in infos], dtype=np.float32)
            actor, priv = self.obs_to_tensors(obs)
            buf.add(t, actor, priv, out["action"], out["logp"], out["value"], torch.as_tensor(reward),
                    torch.as_tensor(discount), torch.as_tensor(trunc), final_value)
            buf.boot_value[t] = out["boot_value"]
            obs = next_obs
        # next_value[t] = V_boot(obs at t+1) unless env truncated at t (then it already holds V_boot(final_obs))
        nv, tr = buf.next_value, buf.trunc
        nv[:-1] = torch.where(tr[:-1], nv[:-1], buf.boot_value[1:])
        nv[-1] = torch.where(tr[-1], nv[-1], self.value(obs))
        return obs, episodes

    # ------------------------------------------------------------------ learning

    def update(self) -> dict[str, float]:
        """compute_advantages, then `epochs` passes of shuffled minibatches:
            actor:   clipped surrogate + entropy_coef * entropy / log(C)   (advantages normalized per minibatch)
            critics: each distinct critic: MSE(value, return), all on the same return target
                     (with value_norm: MSE(z, (return - mean) / std), after the statistics are updated
                     with this rollout's returns and every critic's last layer is rescaled so its
                     real-unit outputs are unchanged)
        Returns averaged {"policy_loss", "value_loss", "entropy", "kl", "clipfrac"}, plus
        "value_loss_boot" for two-critic arms; entropy is normalized by log(C) (1 = uniform over slots);
        value losses are always in real (scaled) units.
        After it returns, buffer.value / buffer.boot_value / buffer.ret hold this rollout's baseline
        values, bootstrap values and returns (for explained variance)."""
        p = self.cfg["ppo"]
        compute_advantages(self.buffer, p["lam"], self.reward_scale)
        vn = self.value_norm
        slots = self._critic_slots()
        if vn is not None:
            old = vn.update(self.buffer.ret)
            for _, critic, _ in slots:
                preserve_outputs(critic.output_layer(), old, (vn.mean.item(), vn.std.item()))
        log_c = float(np.log(self.cache_size))
        keys = ["policy_loss", "entropy", "kl", "clipfrac"] + ["value_loss" + s for s, _, _ in slots]
        stats: dict[str, list[float]] = {k: [] for k in keys}
        for _ in range(p["epochs"]):
            for mb in self.buffer.minibatches(p["minibatch"]):
                dist = self.actor.dist(mb["actor"])
                logp = dist.log_prob(mb["action"])
                log_ratio = logp - mb["logp"]
                ratio = log_ratio.exp()
                adv = mb["advantage"]
                adv = (adv - adv.mean()) / (adv.std(correction=0) + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * adv).mean()
                entropy = dist.entropy().mean() / log_c
                self._step(self.actor_opt, self.actor, policy_loss - p["entropy_coef"] * entropy)

                target = mb["return"] if vn is None else vn.normalize(mb["return"])
                for suffix, critic, opt in slots:
                    pred = critic(*self._inputs(critic, mb["actor"], mb.get("priv")))
                    value_loss = (pred - target).pow(2).mean()
                    self._step(opt, critic, value_loss)
                    stats["value_loss" + suffix].append(
                        value_loss.item() * (1.0 if vn is None else vn.std.item() ** 2))

                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > p["clip"]).float().mean().item())
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def _step(self, opt: torch.optim.Optimizer, net: torch.nn.Module, loss: torch.Tensor) -> None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), self.cfg["ppo"]["max_grad_norm"])
        opt.step()

    def policy_gradient(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Flat gradient of -(advantage * logp(action)).mean() w.r.t. actor parameters at the current
        weights. Does not change any weights or touch the critic. Used for gradient variance (H1).
        Uses the raw (unnormalized) advantages, i.e. the plain policy-gradient estimator."""
        params = [q for q in self.actor.parameters() if q.requires_grad]
        logp = self.actor.dist(batch["actor"]).log_prob(batch["action"])
        grads = torch.autograd.grad(-(batch["advantage"] * logp).mean(), params)
        return torch.cat([g.reshape(-1) for g in grads])

    # ------------------------------------------------------------------ evaluation / checkpoints

    def as_policy(self) -> Callable[[CacheEnv], int]:
        """Greedy baseline-style policy(env) -> slot (argmax logits on env.observe()["actor"]).
        Works with sim.policies.evaluate / run_episode."""
        actor, device = self.actor, self.device

        @torch.no_grad()
        def policy(env: CacheEnv) -> int:
            obs = torch.as_tensor(env.observe()["actor"], device=device).unsqueeze(0)
            return int(actor(obs).argmax(dim=-1).item())

        return policy

    def state_dict(self) -> dict:
        """Actor, critic, both optimizers, critic_name (the arm), cache_size, value_norm statistics
        (or None); for two-critic arms also boot_critic and boot_critic_opt."""
        state = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                 "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                 "critic_name": self.critic_name, "cache_size": self.cache_size,
                 "value_norm": None if self.value_norm is None else self.value_norm.state_dict()}
        if self.separate_boot:
            state["boot_critic"] = self.boot_critic.state_dict()
            state["boot_critic_opt"] = self.boot_critic_opt.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        """Raises ValueError if the checkpoint is for a different critic or cache size, or was saved
        with value_norm on and loaded with it off (or the reverse)."""
        for k in ("critic_name", "cache_size"):
            if state[k] != getattr(self, k):
                raise ValueError(f"checkpoint {k}={state[k]!r} but agent has {getattr(self, k)!r}")
        vn = state.get("value_norm")          # absent in checkpoints from before value_norm existed
        if (vn is None) != (self.value_norm is None):
            raise ValueError(f"checkpoint value_norm={'on' if vn else 'off'} but agent has "
                             f"value_norm={'on' if self.value_norm else 'off'}")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        if self.separate_boot:
            self.boot_critic.load_state_dict(state["boot_critic"])
            self.boot_critic_opt.load_state_dict(state["boot_critic_opt"])
        if vn is not None:
            self.value_norm.load_state_dict(vn)
