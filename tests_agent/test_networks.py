"""T1: actor/critic networks treat cache slots as a set; actor never sees priv."""
import inspect
import math

import pytest
import torch

from agent import networks
from agent.networks import Actor, StandardCritic
from sim.cache_env import ACTOR_DIM, PRIV_DIM

H = 16


def _obs(b: int, c: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.rand(b, c, ACTOR_DIM) * 5, torch.rand(b, c, PRIV_DIM)


@pytest.mark.parametrize("c", [8, 64, 1024])
def test_output_shapes(c):
    a, p = _obs(2, c)
    assert Actor(H)(a).shape == (2, c)
    assert StandardCritic(H)(a, p).shape == (2,)


def test_actor_takes_only_actor_obs():
    assert list(inspect.signature(Actor.forward).parameters) == ["self", "actor_obs"]


def test_slot_permutation(fake_obs):
    a = fake_obs["actor"]
    perm = torch.randperm(a.shape[1])
    actor, critic = Actor(H), StandardCritic(H)
    assert torch.allclose(actor(a)[:, perm], actor(a[:, perm]), atol=1e-5)
    assert torch.allclose(critic(a), critic(a[:, perm]), atol=1e-5)


@pytest.mark.parametrize("name", list(networks.CRITICS))
def test_critic_contract(name, fake_obs):
    cls = networks.CRITICS[name]
    critic = networks.make_critic(name, H)
    a, p = fake_obs["actor"], fake_obs["priv"]
    v = critic(a, p)
    assert v.shape == (a.shape[0],)
    perm = torch.randperm(a.shape[1])
    assert torch.allclose(v, critic(a[:, perm], p[:, perm]), atol=1e-5)
    if not cls.uses_priv:
        assert torch.equal(critic(a, None), critic(a, torch.randn_like(p)))


@pytest.mark.parametrize("c", [8, 64])
def test_initial_policy_near_uniform(c):
    a, _ = _obs(4, c)
    ent = Actor(H).dist(a).entropy()
    assert (ent > 0.98 * math.log(c)).all()


def test_gradients_flow(fake_obs):
    actor, critic = Actor(H), StandardCritic(H)
    (actor(fake_obs["actor"]).sum() + critic(fake_obs["actor"]).sum()).backward()
    for net in (actor, critic):
        for n, prm in net.named_parameters():
            assert prm.grad is not None and torch.isfinite(prm.grad).all(), n


def test_param_counts_positive():
    assert sum(p.numel() for p in Actor(H).parameters()) > 0
    assert sum(p.numel() for p in StandardCritic(H).parameters()) > 0


def test_no_parameter_sharing():
    actor, critic = Actor(H), StandardCritic(H)
    assert not {id(p) for p in actor.parameters()} & {id(p) for p in critic.parameters()}
