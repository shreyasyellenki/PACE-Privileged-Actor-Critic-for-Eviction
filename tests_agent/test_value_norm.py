"""Value normalization (ppo.value_norm): the critic predicts (G - mean) / std; PPO sees real units."""
import copy

import pytest
import torch
import torch.nn as nn

from agent.networks import CRITICS, Critic, PrivilegedCritic, StandardCritic, make_critic
from agent.ppo import PPOAgent, ValueNormalizer, preserve_outputs
from sim.cache_env import VecCacheEnv

C, H = 8, 16


def cfg_with(small_cfg, on: bool):
    cfg = copy.deepcopy(small_cfg)
    cfg["ppo"]["value_norm"] = on
    return cfg


def agent_with_rollout(cfg, trace, critic="standard"):
    agent = PPOAgent(C, critic, cfg)
    venv = VecCacheEnv(trace, C, cfg["n_envs"], seed=0, episode_len=cfg["episode_len"])
    obs, _ = venv.reset()
    obs, _ = agent.collect_rollout(venv, obs)
    return agent, venv, obs


# ---- ValueNormalizer ----

def test_first_update_sets_statistics_then_moving_average():
    vn = ValueNormalizer(rate=0.25)
    x = torch.tensor([-0.61, -0.60, -0.59, -0.62])
    assert vn.update(x) == (0.0, 1.0)                                   # returns the old (mean, std)
    assert vn.mean.item() == pytest.approx(x.double().mean().item())
    assert vn.std.item() == pytest.approx(x.double().std(correction=0).item(), rel=1e-6)
    y = torch.tensor([-0.50, -0.52])
    vn.update(y)
    assert vn.mean.item() == pytest.approx(0.75 * x.double().mean().item() + 0.25 * y.double().mean().item())


def test_normalize_round_trip_and_std_floor():
    vn = ValueNormalizer()
    vn.update(torch.tensor([-0.61, -0.60, -0.59]))
    z = torch.tensor([-1.0, 0.0, 2.0])
    assert torch.allclose(vn.normalize(vn.denormalize(z)), z, atol=1e-5)
    flat = ValueNormalizer()
    flat.update(torch.full((5,), -0.6))                                 # zero variance: no nan / inf
    assert flat.std.item() > 0 and torch.isfinite(flat.normalize(torch.tensor([-0.6]))).all()
    with pytest.raises(ValueError, match="value_norm_rate"):
        ValueNormalizer(rate=0.0)


@pytest.mark.parametrize("name", list(CRITICS))
def test_preserve_outputs_keeps_real_values(name, fake_obs):
    """PopArt: after the statistics change, mean + std * z is identical for every input."""
    critic = make_critic(name, H)
    a, p = fake_obs["actor"], fake_obs["priv"]
    old, new = (-0.6, 0.008), (-0.55, 0.012)
    with torch.no_grad():
        before = old[0] + old[1] * critic(a, p)
        preserve_outputs(critic.output_layer(), old, new)
        after = new[0] + new[1] * critic(a, p)
    assert torch.allclose(before, after, atol=1e-6)


def test_output_layer():
    for cls in (StandardCritic, PrivilegedCritic):
        layer = cls(H).output_layer()
        assert isinstance(layer, nn.Linear) and layer.out_features == 1

    class NoHead(Critic):
        pass
    with pytest.raises(TypeError, match="output_layer"):
        NoHead(H).output_layer()


def test_normalization_fixes_a_near_constant_target():
    """The problem fix F addresses: returns ~ -0.6 +- 0.008. Same critic, same optimizer, same steps:
    with the target normalized it explains most of the variation; predicting it directly does not."""
    g = torch.Generator().manual_seed(0)

    def data(n):
        a, p = torch.rand(n, C, 5, generator=g) * 1.5, torch.rand(n, C, 3, generator=g)
        return a, p, -0.6 + 0.008 * (2 * p[..., 0].mean(-1) - 1) * 3.5      # std ~ 0.006
    # measured over 5 seeds: normalized EV 0.987 to 0.997, direct EV -3 to -34
    (a, p, y), (ta, tp, ty) = data(2048), data(1024)
    ev = {}
    for norm in (False, True):
        torch.manual_seed(0)
        critic = PrivilegedCritic(H)
        opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
        mu, sd = (y.mean(), y.std()) if norm else (0.0, 1.0)
        for _ in range(1000):
            i = torch.randint(0, len(y), (256,), generator=g)
            opt.zero_grad()
            ((critic(a[i], p[i]) - (y[i] - mu) / sd) ** 2).mean().backward()
            opt.step()
        with torch.no_grad():
            pred = mu + sd * critic(ta, tp)
        ev[norm] = 1 - ((ty - pred).var() / ty.var()).item()
    assert ev[True] > 0.8 and ev[False] < 0.3, ev


# ---- PPOAgent with value_norm ----

def test_update_sets_statistics_from_returns(small_cfg, tiny_trace):
    agent, _, _ = agent_with_rollout(cfg_with(small_cfg, True), tiny_trace)
    assert agent.value_norm is not None and not agent.value_norm.initialized
    agent.update()
    vn = agent.value_norm
    assert vn.initialized and vn.mean.item() == pytest.approx(agent.buffer.ret.double().mean().item(), rel=1e-5)


def test_values_stay_in_real_units_when_statistics_change(small_cfg, tiny_trace):
    """Right after update() refreshes the statistics (before any gradient step), agent.value is unchanged."""
    agent, _, obs = agent_with_rollout(cfg_with(small_cfg, True), tiny_trace)
    agent.update()                                       # initializes the stats
    agent2, _, _ = agent_with_rollout(cfg_with(small_cfg, True), tiny_trace)
    agent.buffer = agent2.buffer                         # a different rollout -> different statistics
    before = agent.value(obs)
    vn = agent.value_norm
    old = vn.update(agent.buffer.ret * 1.3 - 0.1)
    preserve_outputs(agent.critic.output_layer(), old, (vn.mean.item(), vn.std.item()))
    assert (vn.mean.item(), vn.std.item()) != pytest.approx(old)
    assert torch.allclose(agent.value(obs), before, atol=1e-5)


@pytest.mark.parametrize("critic", ["standard", "privileged"])
def test_value_norm_trains_and_logs_real_units(small_cfg, tiny_trace, critic):
    agent, _, _ = agent_with_rollout(cfg_with(small_cfg, True), tiny_trace, critic)
    losses = [agent.update()["value_loss"] for _ in range(15)]
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
    # logged in real units: same order as the squared spread of the returns, not ~1
    assert losses[-1] < 10 * agent.buffer.ret.var().item() + 1e-3


def test_checkpoint_round_trip_and_mismatch(small_cfg, tiny_trace):
    on, off = cfg_with(small_cfg, True), cfg_with(small_cfg, False)
    agent, _, obs = agent_with_rollout(on, tiny_trace)
    agent.update()
    other = PPOAgent(C, "standard", on)
    other.load_state_dict(copy.deepcopy(agent.state_dict()))
    assert torch.equal(agent.value(obs), other.value(obs))
    with pytest.raises(ValueError, match="value_norm"):
        PPOAgent(C, "standard", off).load_state_dict(agent.state_dict())
    legacy = PPOAgent(C, "standard", off).state_dict()
    del legacy["value_norm"]                              # checkpoint from before value_norm existed
    PPOAgent(C, "standard", off).load_state_dict(legacy)


def test_config_without_value_norm_keys_means_off(small_cfg):
    cfg = copy.deepcopy(small_cfg)
    del cfg["ppo"]["value_norm"], cfg["ppo"]["value_norm_rate"]   # e.g. the cfg inside an old checkpoint
    assert PPOAgent(C, "standard", cfg).value_norm is None
