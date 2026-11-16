"""Experiment arms: which critic is the baseline (subtracted) and which is the bootstrap (inside the return).

"mixed" = privileged baseline + standard bootstrap; "reverse" = standard baseline + privileged bootstrap.
These tests check the separation that makes the two-critic arms meaningful: the return never depends on the baseline critic, the advantage is return - baseline,
both critics are trained on the same target, and the actor still never sees priv.
"""
import csv
import os

import numpy as np
import pytest
import torch

from agent import networks
from agent.ppo import ARMS, PPOAgent, RolloutBuffer, arm_roles, compute_advantages
from scripts.train import train
from sim.cache_env import ACTOR_DIM, VecCacheEnv

C = 8


def make_agent(cfg, arm):
    return PPOAgent(C, arm, cfg)


def rollout(agent, cfg, trace, seed=0):
    venv = VecCacheEnv(trace, C, cfg["n_envs"], seed=seed, episode_len=cfg["episode_len"])
    obs, _ = venv.reset()
    agent.collect_rollout(venv, obs)
    return venv


# ------------------------------------------------------------------ roles

def test_arm_roles():
    assert arm_roles("standard") == ("standard", "standard")
    assert arm_roles("privileged") == ("privileged", "privileged")
    assert arm_roles("mixed") == ("privileged", "standard")
    assert arm_roles("reverse") == ("standard", "privileged")
    assert set(ARMS) == {"standard", "privileged", "mixed", "reverse"}
    with pytest.raises(ValueError, match="mixed"):
        arm_roles("nope")


@pytest.mark.parametrize("arm", ["standard", "privileged"])
def test_single_critic_arms_share_one_network(small_cfg, arm):
    agent = make_agent(small_cfg, arm)
    assert agent.boot_critic is agent.critic and not agent.separate_boot


def test_mixed_has_two_critics_with_the_right_jobs(small_cfg):
    agent = make_agent(small_cfg, "mixed")
    assert agent.separate_boot
    assert isinstance(agent.critic, networks.PrivilegedCritic)        # baseline
    assert isinstance(agent.boot_critic, networks.StandardCritic)     # bootstrap
    assert agent.boot_critic_opt is not agent.critic_opt
    assert agent.buffer.store_priv                                    # baseline needs priv


def test_reverse_has_two_critics_with_the_right_jobs(small_cfg):
    agent = make_agent(small_cfg, "reverse")
    assert agent.separate_boot
    assert isinstance(agent.critic, networks.StandardCritic)          # baseline
    assert isinstance(agent.boot_critic, networks.PrivilegedCritic)   # bootstrap
    assert agent.buffer.store_priv                                    # bootstrap needs priv
    assert agent.critic_inputs(agent.buffer.flat())[1] is None        # baseline never gets priv


# ------------------------------------------------------------------ advantages

def _random_buffer(T=6, N=3, seed=0, separate=True):
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer(T, N, C, store_priv=False)
    for t in range(T):
        v = torch.randn(N, generator=g)
        buf.add(t, torch.zeros(N, C, ACTOR_DIM), None, torch.zeros(N, dtype=torch.int64), torch.zeros(N), v,
                -torch.rand(N, generator=g), torch.rand(N, generator=g) * 0.5 + 0.5,
                torch.rand(N, generator=g) < 0.2, torch.randn(N, generator=g))
        if separate:
            buf.boot_value[t] = torch.randn(N, generator=g)
    return buf


@pytest.mark.parametrize("lam", [1.0, 0.9, 0.0])
def test_return_ignores_baseline_and_advantage_subtracts_it(lam):
    a, b = _random_buffer(), _random_buffer()
    b.value.copy_(torch.randn_like(b.value))            # different baseline, same everything else
    compute_advantages(a, lam)
    compute_advantages(b, lam)
    assert torch.allclose(a.ret, b.ret)                 # return built from the bootstrap critic only
    for buf in (a, b):
        assert torch.allclose(buf.advantage, buf.ret - buf.value, atol=1e-6)


def test_single_critic_gives_plain_gae():
    """With boot_value == value the result is the usual GAE (unchanged behaviour)."""
    buf = _random_buffer(separate=False, T=5, N=1)
    compute_advantages(buf, lam=0.95)
    gae, expect = 0.0, torch.zeros(5)
    for t in reversed(range(5)):
        delta = buf.reward[t, 0] + buf.discount[t, 0] * buf.next_value[t, 0] - buf.value[t, 0]
        gae = delta + buf.discount[t, 0] * 0.95 * (0.0 if buf.trunc[t, 0] else 1.0) * gae
        expect[t] = gae
    assert torch.allclose(buf.advantage[:, 0], expect, atol=1e-6)
    assert torch.allclose(buf.ret, buf.advantage + buf.value, atol=1e-6)


# ------------------------------------------------------------------ rollouts

@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_two_critic_rollout_values_come_from_the_right_critic(small_cfg, tiny_trace, arm):
    agent = make_agent(small_cfg, arm)
    rollout(agent, small_cfg, tiny_trace)
    buf = agent.buffer
    flat_actor = buf.actor.reshape(-1, C, ACTOR_DIM)
    flat_priv = buf.priv.reshape(flat_actor.shape[0], C, -1)
    with torch.no_grad():
        base = agent._critic_value(flat_actor, flat_priv, agent.critic).reshape(buf.value.shape)
        boot = agent._critic_value(flat_actor, flat_priv, agent.boot_critic).reshape(buf.value.shape)
    assert torch.allclose(buf.value, base, atol=1e-5)
    assert torch.allclose(buf.boot_value, boot, atol=1e-5)
    assert not torch.allclose(buf.value, buf.boot_value)
    # next_value bootstraps with the bootstrap critic
    nt = ~buf.trunc[:-1]
    assert torch.allclose(buf.next_value[:-1][nt], buf.boot_value[1:][nt], atol=1e-6)


@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_two_critic_return_does_not_depend_on_baseline_critic(small_cfg, tiny_trace, arm):
    """Scrambling the privileged (baseline) critic changes advantages but not returns."""
    agent = make_agent(small_cfg, arm)
    other = make_agent(small_cfg, arm)
    other.boot_critic.load_state_dict(agent.boot_critic.state_dict())
    other.actor.load_state_dict(agent.actor.state_dict())
    with torch.no_grad():
        for p in other.critic.parameters():
            p.add_(torch.randn_like(p))
    torch.manual_seed(1)
    rollout(agent, small_cfg, tiny_trace, seed=3)
    compute_advantages(agent.buffer, small_cfg["ppo"]["lam"], agent.reward_scale)
    ref = agent.buffer.ret.clone()
    torch.manual_seed(1)
    rollout(other, small_cfg, tiny_trace, seed=3)
    compute_advantages(other.buffer, small_cfg["ppo"]["lam"], other.reward_scale)
    assert torch.allclose(other.buffer.ret, ref, atol=1e-6)
    assert not torch.allclose(other.buffer.advantage, agent.buffer.advantage)


@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_two_critic_update_trains_both_critics_and_actor_never_sees_priv(small_cfg, tiny_trace, arm):
    agent = make_agent(small_cfg, arm)
    rollout(agent, small_cfg, tiny_trace)
    before = {n: [p.clone() for p in net.parameters()]
              for n, net in (("actor", agent.actor), ("base", agent.critic), ("boot", agent.boot_critic))}
    stats = agent.update()
    assert {"value_loss", "value_loss_boot"} <= set(stats)
    for n, net in (("actor", agent.actor), ("base", agent.critic), ("boot", agent.boot_critic)):
        assert any(not torch.equal(b, a) for b, a in zip(before[n], net.parameters())), n
    # actor output is independent of priv: it takes only actor features
    flat = agent.buffer.flat()
    assert agent.actor(flat["actor"][:4]).shape == (4, C)
    assert "priv" not in agent.actor.forward.__code__.co_varnames


@pytest.mark.parametrize("arm", ["standard", "privileged"])
def test_single_critic_update_reports_no_boot_loss(small_cfg, tiny_trace, arm):
    agent = make_agent(small_cfg, arm)
    rollout(agent, small_cfg, tiny_trace)
    assert "value_loss_boot" not in agent.update()


@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_two_critic_value_norm_preserves_both_critics(small_cfg, tiny_trace, arm):
    """The shared normalizer rescales both critics, so their real-unit outputs survive the stats update."""
    agent = make_agent(small_cfg, arm)
    assert agent.value_norm is not None
    rollout(agent, small_cfg, tiny_trace)
    flat = agent.buffer.flat()
    a, p = flat["actor"][:16], flat["priv"][:16]
    with torch.no_grad():
        before = [agent._critic_value(a, p, c) for c in (agent.critic, agent.boot_critic)]
    from agent.ppo import preserve_outputs
    old = agent.value_norm.update(agent.buffer.ret * 3 + 1)       # big shift in the statistics
    new = (agent.value_norm.mean.item(), agent.value_norm.std.item())
    for c in (agent.critic, agent.boot_critic):
        preserve_outputs(c.output_layer(), old, new)
    with torch.no_grad():
        after = [agent._critic_value(a, p, c) for c in (agent.critic, agent.boot_critic)]
    for b, x in zip(before, after):
        assert torch.allclose(b, x, atol=1e-4)


# ------------------------------------------------------------------ checkpoints and training

@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_two_critic_checkpoint_roundtrip(small_cfg, tiny_trace, arm):
    agent = make_agent(small_cfg, arm)
    rollout(agent, small_cfg, tiny_trace)
    agent.update()
    state = agent.state_dict()
    assert {"boot_critic", "boot_critic_opt"} <= set(state)
    other = make_agent(small_cfg, arm)
    other.load_state_dict(state)
    obs = {"actor": agent.buffer.actor[0].numpy(), "priv": agent.buffer.priv[0].numpy()}
    assert torch.equal(agent.value(obs), other.value(obs))                      # bootstrap critic
    assert torch.equal(agent.act(obs)["value"], other.act(obs)["value"])        # baseline critic
    with pytest.raises(ValueError, match="critic_name"):
        make_agent(small_cfg, "privileged").load_state_dict(state)


@pytest.mark.parametrize("arm", ["mixed", "reverse"])
def test_train_two_critic_writes_boot_columns(small_cfg, tiny_trace, tmp_path, arm):
    path = train(small_cfg, arm, C, 0, out_dir=str(tmp_path), trace=tiny_trace,
                 total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    assert os.path.basename(path) == f"{arm}_c8_s0.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for r in rows:
        assert r["value_loss_boot"] != "" and np.isfinite(float(r["value_loss_boot"]))
        assert r["explained_var_boot"] != ""


def test_train_standard_leaves_boot_columns_blank(small_cfg, tiny_trace, tmp_path):
    path = train(small_cfg, "standard", C, 0, out_dir=str(tmp_path), trace=tiny_trace,
                 total_decisions=small_cfg["ppo"]["rollout_decisions"])
    with open(path) as f:
        r = next(csv.DictReader(f))
    assert r["value_loss_boot"] == "" and r["explained_var_boot"] == ""
