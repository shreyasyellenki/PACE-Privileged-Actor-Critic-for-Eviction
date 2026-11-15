"""T1: actor/critic networks treat cache slots as a set; actor never sees priv.
PrivilegedCritic uses priv, needs it, and differs from StandardCritic only in input width."""
import inspect
import math

import pytest
import torch

from agent import networks
from agent.networks import Actor, PrivilegedCritic, StandardCritic
from sim.cache_env import ACTOR_DIM, PRIV_DIM

H = 16


def _obs(b: int, c: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.rand(b, c, ACTOR_DIM) * 1.5, torch.rand(b, c, PRIV_DIM)   # env scales (see cache_env)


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


# ---- PrivilegedCritic ----

def test_privileged_critic_is_registered():
    assert networks.CRITICS["privileged"] is PrivilegedCritic
    assert PrivilegedCritic.uses_priv is True


def test_privileged_critic_uses_priv(fake_obs):
    a, p = fake_obs["actor"], fake_obs["priv"]
    critic = PrivilegedCritic(H)
    assert not torch.allclose(critic(a, p), critic(a, torch.rand_like(p)))


def test_privileged_critic_requires_priv(fake_obs):
    with pytest.raises(ValueError, match="priv_obs"):
        PrivilegedCritic(H)(fake_obs["actor"], None)


def test_critics_differ_only_in_input_width():
    """Same hidden size and head; the only extra weights are the PRIV_DIM input columns."""
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(PrivilegedCritic(H)) - n(StandardCritic(H)) == PRIV_DIM * H
    std, prv = StandardCritic(H).state_dict(), PrivilegedCritic(H).state_dict()
    assert std.keys() == prv.keys()
    first = "encoder.net.0.0.weight"
    assert std[first].shape == (H, ACTOR_DIM) and prv[first].shape == (H, ACTOR_DIM + PRIV_DIM)
    assert all(std[k].shape == prv[k].shape for k in std if k != first)


def test_privileged_critic_fits_a_future_only_target():
    """Target = mean next-use distance over slots, which only priv contains. On HELD-OUT data the
    privileged critic must fit it far better than the standard one (which can only memorize).

    Inputs use the env's scales (actor [0, 1.5], priv [0, 1]). With 1000 steps the worst of 8 seeds
    was a ratio of 0.035 (500 steps: up to 0.41). Before the actor features were divided by
    log1p(4C) (raw values ~[0, 5]), even 2000 steps only reached 0.09, and 500 steps up to 1.35."""
    c = 8

    def data(n):
        a, p = _obs(n, c)
        return a, p, p[..., 0].mean(dim=-1)

    train, test = data(2048), data(1024)
    mse = {}
    for cls in (StandardCritic, PrivilegedCritic):
        critic = cls(H)
        opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
        for _ in range(1000):
            i = torch.randint(0, len(train[2]), (256,))
            opt.zero_grad()
            ((critic(train[0][i], train[1][i]) - train[2][i]) ** 2).mean().backward()
            opt.step()
        with torch.no_grad():
            mse[cls.__name__] = ((critic(test[0], test[1]) - test[2]) ** 2).mean().item()
    assert mse["PrivilegedCritic"] < 0.25 * mse["StandardCritic"], mse
