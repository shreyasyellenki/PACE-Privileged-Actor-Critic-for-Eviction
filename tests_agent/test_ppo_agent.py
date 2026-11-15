"""T4: PPOAgent acting, rollout collection, update, hooks, checkpoints, and a learning check."""
import copy

import numpy as np
import pytest
import torch

from agent import networks
from agent.networks import Critic, SlotEncoder, mlp
from agent.ppo import PPOAgent
from sim.cache_env import ACTOR_DIM, PRIV_DIM, VecCacheEnv
from sim.policies import evaluate
from sim.traces import make_trace

C = 8


class RecordingVecEnv(VecCacheEnv):
    """VecCacheEnv that remembers every step's infos (to check final_obs bootstrapping)."""

    def step(self, actions):
        out = super().step(actions)
        self.log.append(out[4])
        return out


class PrivProbeCritic(Critic):
    """Minimal privileged critic, only to test that priv flows through the agent."""

    uses_priv = True

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        self.encoder = SlotEncoder(ACTOR_DIM + PRIV_DIM, hidden)
        self.head = mlp([2 * hidden, hidden, 1])

    def forward(self, actor_obs, priv_obs=None):
        return self.head(self.encoder(torch.cat([actor_obs, priv_obs], dim=-1))[1]).squeeze(-1)


def make(cfg, trace, critic="standard", episode_len=None, recording=False):
    if episode_len is not None:
        cfg = {**cfg, "episode_len": episode_len}
    agent = PPOAgent(C, critic, cfg)
    cls = RecordingVecEnv if recording else VecCacheEnv
    venv = cls(trace, C, cfg["n_envs"], seed=0, episode_len=cfg["episode_len"])
    venv.log = []
    obs, _ = venv.reset()
    return agent, venv, obs


@pytest.fixture
def priv_critic(monkeypatch):
    monkeypatch.setitem(networks.CRITICS, "probe", PrivProbeCritic)
    return "probe"


def test_act_shapes_and_log_probs(small_cfg, tiny_trace):
    agent, _, obs = make(small_cfg, tiny_trace)
    out = agent.act(obs)
    n = small_cfg["n_envs"]
    assert out["action"].shape == (n,) and out["action"].dtype == torch.int64
    assert ((out["action"] >= 0) & (out["action"] < C)).all()
    assert out["value"].shape == (n,)
    expected = agent.actor.dist(torch.as_tensor(obs["actor"])).log_prob(out["action"])
    assert torch.allclose(out["logp"], expected, atol=1e-6)


def test_standard_critic_never_gets_priv(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    assert agent.obs_to_tensors(obs)[1] is None
    agent.collect_rollout(venv, obs)
    assert agent.buffer.priv is None
    assert agent.critic_inputs(agent.buffer.flat())[1] is None


def test_rollout_bootstraps_from_final_obs(small_cfg, tiny_trace):
    cfg = copy.deepcopy(small_cfg)
    cfg["ppo"]["rollout_decisions"] = cfg["n_envs"] * 64
    agent, venv, obs = make(cfg, tiny_trace, episode_len=60, recording=True)
    _, episodes = agent.collect_rollout(venv, obs)
    buf = agent.buffer
    assert buf.trunc.any(), "episode_len too long for this test to see a truncation"
    assert len(episodes) == int(buf.trunc.sum())
    for t, infos in enumerate(venv.log):
        for i, info in enumerate(infos):
            if buf.trunc[t, i]:
                final = {k: info["final_obs"][k][None] for k in ("actor", "priv")}
                assert torch.allclose(buf.next_value[t, i], agent.value(final)[0], atol=1e-6)
            elif t + 1 < buf.n_steps:
                assert buf.next_value[t, i] == buf.value[t + 1, i]
            assert buf.discount[t, i] == pytest.approx(info["discount"], rel=1e-6)


def test_stored_log_probs_match_policy_before_update(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    agent.collect_rollout(venv, obs)
    flat = agent.buffer.flat()
    logp = agent.actor.dist(flat["actor"]).log_prob(flat["action"])
    assert torch.allclose(logp, flat["logp"], atol=1e-5)   # first minibatch ratio == 1


def test_update_returns_finite_stats_and_changes_both_nets(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    before = [p.clone() for p in (*agent.actor.parameters(), *agent.critic.parameters())]
    agent.collect_rollout(venv, obs)
    stats = agent.update()
    assert set(stats) == {"policy_loss", "value_loss", "entropy", "kl", "clipfrac"}
    assert all(np.isfinite(v) for v in stats.values())
    assert 0 < stats["entropy"] <= 1 + 1e-6 and stats["kl"] >= -1e-6
    after = [*agent.actor.parameters(), *agent.critic.parameters()]
    n_actor = len(list(agent.actor.parameters()))
    assert any(not torch.equal(b, a) for b, a in zip(before[:n_actor], after[:n_actor]))
    assert any(not torch.equal(b, a) for b, a in zip(before[n_actor:], after[n_actor:]))
    assert torch.allclose(agent.buffer.ret, agent.buffer.advantage + agent.buffer.value)


def test_value_loss_falls_on_a_fixed_rollout(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    agent.collect_rollout(venv, obs)
    losses = [agent.update()["value_loss"] for _ in range(15)]
    assert losses[-1] < losses[0]


def test_policy_gradient_is_flat_and_side_effect_free(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    agent.collect_rollout(venv, obs)
    agent.update()
    before = {k: v.clone() for k, v in agent.actor.state_dict().items()}
    grads_before = [None if p.grad is None else p.grad.clone()
                    for p in (*agent.actor.parameters(), *agent.critic.parameters())]
    g = agent.policy_gradient(agent.buffer.sample(16))
    assert g.ndim == 1 and g.numel() == sum(p.numel() for p in agent.actor.parameters())
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    assert all(torch.equal(before[k], v) for k, v in agent.actor.state_dict().items())
    grads_after = [p.grad for p in (*agent.actor.parameters(), *agent.critic.parameters())]
    assert all((b is None and a is None) or torch.equal(b, a) for b, a in zip(grads_before, grads_after))
    g2 = agent.policy_gradient(agent.buffer.sample(16, generator=torch.Generator().manual_seed(0)))
    g3 = agent.policy_gradient(agent.buffer.sample(16, generator=torch.Generator().manual_seed(0)))
    assert torch.equal(g2, g3)


def test_privileged_critic_plugs_in(small_cfg, tiny_trace, priv_critic):
    agent, venv, obs = make(small_cfg, tiny_trace, critic=priv_critic)
    assert agent.obs_to_tensors(obs)[1] is not None
    agent.collect_rollout(venv, obs)
    assert agent.buffer.priv is not None and agent.buffer.priv.abs().sum() > 0
    assert agent.critic_inputs(agent.buffer.flat())[1] is not None
    assert np.isfinite(agent.update()["value_loss"])


def test_real_privileged_critic_trains_end_to_end(small_cfg, tiny_trace):
    """The registered "privileged" critic: priv is stored and routed, the update trains it, its
    values depend on the stored priv, and a checkpoint round-trips."""
    agent, venv, obs = make(small_cfg, tiny_trace, critic="privileged")
    assert isinstance(agent.critic, networks.PrivilegedCritic)
    before = [p.clone() for p in agent.critic.parameters()]
    agent.collect_rollout(venv, obs)
    assert agent.buffer.priv is not None and agent.buffer.priv.abs().sum() > 0
    stats = agent.update()
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(b, a) for b, a in zip(before, agent.critic.parameters()))
    flat = agent.buffer.flat()
    actor_obs, priv_obs = agent.critic_inputs(flat)
    with torch.no_grad():
        assert not torch.allclose(agent.critic(actor_obs, priv_obs),
                                  agent.critic(actor_obs, priv_obs[torch.randperm(len(priv_obs))]))
    other = PPOAgent(C, "privileged", small_cfg)
    other.load_state_dict(copy.deepcopy(agent.state_dict()))
    with torch.no_grad():
        assert torch.equal(agent.critic(actor_obs, priv_obs), other.critic(actor_obs, priv_obs))


def test_as_policy_works_with_evaluate(small_cfg, tiny_trace):
    agent, _, _ = make(small_cfg, tiny_trace)
    policy = agent.as_policy()
    kw = dict(n_episodes=2, episode_len=small_cfg["episode_len"])
    mr = evaluate(tiny_trace, C, policy, **kw)
    assert 0 <= mr <= 1
    assert evaluate(tiny_trace, C, policy, **kw) == mr   # greedy -> deterministic


def test_state_dict_round_trip(small_cfg, tiny_trace):
    agent, venv, obs = make(small_cfg, tiny_trace)
    agent.collect_rollout(venv, obs)
    agent.update()
    other = PPOAgent(C, "standard", small_cfg)
    other.load_state_dict(copy.deepcopy(agent.state_dict()))
    a = torch.as_tensor(obs["actor"])
    assert torch.equal(agent.actor(a), other.actor(a))
    assert torch.equal(agent.critic(a), other.critic(a))
    with pytest.raises(ValueError, match="cache_size"):
        PPOAgent(C * 2, "standard", small_cfg).load_state_dict(agent.state_dict())


@pytest.mark.slow
def test_learns_to_beat_lru_with_a_short_horizon():
    """About 15 s on CPU. Catches sign errors / broken advantages before any expensive run.

    Uses a short discount horizon (gamma = 1 - 1/64) so credit assignment is easy and learning is
    reliable across seeds; with the project's 1 - 1/4096 the targets are ~95% critic bootstrap and
    early learning at this budget is too noisy to assert on."""
    from agent.config import load_config
    from sim.policies import lru
    gamma = 1 - 1 / 64
    torch.manual_seed(0)
    cfg = load_config()
    cfg["n_envs"], cfg["episode_len"] = 16, 4000
    cfg["ppo"].update(rollout_decisions=16 * 128, minibatch=512, actor_lr=1e-3)
    trace = make_trace(200_000, C, seed=0)
    kw = dict(episode_len=4000)
    lru_mr = evaluate(trace, C, lru, **kw)
    agent = PPOAgent(C, "standard", cfg, gamma=gamma)
    venv = VecCacheEnv(trace, C, 16, seed=0, episode_len=4000, gamma=gamma)
    obs, _ = venv.reset()
    rollout_mr = []
    for _ in range(40):
        obs, _ = agent.collect_rollout(venv, obs)
        agent.update()
        dt = agent.buffer.discount.double().log().sum().item() / np.log(gamma)
        rollout_mr.append(agent.buffer.n_steps * agent.buffer.n_envs / dt)
    assert np.mean(rollout_mr[-5:]) < np.mean(rollout_mr[:5]) - 0.05, rollout_mr
    assert evaluate(trace, C, agent.as_policy(), **kw) < lru_mr
