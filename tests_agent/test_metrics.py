"""agent/metrics.py: explained variance and gradient variance."""
import math

import pytest
import torch

from agent import metrics
from agent.metrics import explained_variance, gradient_variance
from agent.ppo import PPOAgent
from sim.cache_env import VecCacheEnv

C = 8


def test_explained_variance_reference_points():
    r = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(r, r) == pytest.approx(1.0)                      # perfect critic
    assert explained_variance(torch.full_like(r, r.mean()), r) == pytest.approx(0.0)   # predicts the mean
    assert explained_variance(r.flip(0), r) < 0                                # worse than the mean
    assert math.isnan(explained_variance(r, torch.ones(4)))                    # nothing to explain


def test_explained_variance_ignores_shape_and_offset():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(16, 4, generator=g)
    v = r + 0.3 * torch.randn(16, 4, generator=g)
    ev = explained_variance(v, r)
    assert ev == pytest.approx(explained_variance(v.flatten(), r.flatten()))
    assert ev == pytest.approx(explained_variance(v + 5.0, r))   # constant offset in V doesn't count


def _agent_with_rollout(small_cfg, tiny_trace, critic="standard"):
    agent = PPOAgent(C, critic, small_cfg)
    venv = VecCacheEnv(tiny_trace, C, small_cfg["n_envs"], seed=0, episode_len=small_cfg["episode_len"])
    obs, _ = venv.reset()
    agent.collect_rollout(venv, obs)
    agent.update()          # fills buffer.advantage / buffer.ret
    return agent


@pytest.mark.parametrize("critic", ["standard", "privileged"])
def test_gradient_variance_is_finite_and_side_effect_free(small_cfg, tiny_trace, critic):
    agent = _agent_with_rollout(small_cfg, tiny_trace, critic)
    before = {k: v.clone() for k, v in agent.actor.state_dict().items()}
    gv = gradient_variance(agent, n_batches=4, batch_size=16)
    assert math.isfinite(gv) and gv > 0
    assert all(torch.equal(before[k], v) for k, v in agent.actor.state_dict().items())


def test_gradient_variance_scales_with_advantage_squared(small_cfg, tiny_trace):
    """Doubling every advantage doubles each gradient, so the variance must grow exactly 4x."""
    agent = _agent_with_rollout(small_cfg, tiny_trace)
    torch.manual_seed(1)
    gv = gradient_variance(agent, n_batches=4, batch_size=16)
    agent.buffer.advantage.mul_(2)
    torch.manual_seed(1)                                # same minibatches
    assert gradient_variance(agent, n_batches=4, batch_size=16) == pytest.approx(4 * gv, rel=1e-4)
    agent.buffer.advantage.zero_()
    assert gradient_variance(agent, n_batches=4, batch_size=16) == 0.0


def test_gradient_variance_needs_two_batches(small_cfg, tiny_trace):
    agent = _agent_with_rollout(small_cfg, tiny_trace)
    with pytest.raises(ValueError, match="n_batches"):
        gradient_variance(agent, n_batches=1)


def test_train_uses_these_metrics():
    """train.py imports agent.metrics instead of its local fallbacks once they exist."""
    from scripts import train
    assert train.explained_variance is metrics.explained_variance
    assert train.gradient_variance is metrics.gradient_variance
