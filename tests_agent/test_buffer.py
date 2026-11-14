"""T2: RolloutBuffer and compute_advantages."""
import pytest
import torch

from agent.ppo import RolloutBuffer, compute_advantages
from sim.cache_env import ACTOR_DIM, PRIV_DIM

T, N, C = 6, 2, 4
KEYS = {"actor", "action", "logp", "value", "advantage", "return"}


def make_buf(store_priv=False, T=T, N=N, seed=0, trunc_at=None):
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer(T, N, C, store_priv)
    for t in range(T):
        trunc = torch.zeros(N, dtype=torch.bool)
        if trunc_at is not None and t == trunc_at:
            trunc[:] = True
        buf.add(t, actor=torch.rand(N, C, ACTOR_DIM, generator=g),
                priv=torch.rand(N, C, PRIV_DIM, generator=g),
                action=torch.randint(0, C, (N,), generator=g),
                logp=torch.arange(N, dtype=torch.float32) + t * N,
                value=torch.randn(N, generator=g),
                reward=-torch.rand(N, generator=g),
                discount=0.5 + 0.5 * torch.rand(N, generator=g),
                trunc=trunc,
                next_value=torch.randn(N, generator=g))
    cont = ~buf.trunc[:-1]
    buf.next_value[:-1][cont] = buf.value[1:][cont]
    return buf


def mc_reference(buf, scale=1.0):
    adv = torch.zeros(buf.n_steps, buf.n_envs)
    for i in range(buf.n_envs):
        for t in range(buf.n_steps):
            g, prod = 0.0, 1.0
            for k in range(t, buf.n_steps):
                g += prod * scale * buf.reward[k, i].item()
                prod *= buf.discount[k, i].item()
            g += prod * buf.next_value[-1, i].item()
            adv[t, i] = g - buf.value[t, i].item()
    return adv


def test_lam1_matches_monte_carlo():
    buf = make_buf()
    compute_advantages(buf, lam=1.0)
    assert torch.allclose(buf.advantage, mc_reference(buf), atol=1e-5)


def test_truncation_cuts_the_trace():
    t0 = 2
    a, b = make_buf(trunc_at=t0), make_buf(trunc_at=t0)
    b.reward[t0 + 1:] += 10.0
    b.value[t0 + 1:] -= 3.0
    b.next_value[t0 + 1:] += 5.0
    a.next_value[t0] += 7.0
    b.next_value[t0] += 7.0
    compute_advantages(a, lam=1.0)
    compute_advantages(b, lam=1.0)
    assert torch.allclose(a.advantage[:t0 + 1], b.advantage[:t0 + 1])
    expected = a.reward[t0] + a.discount[t0] * a.next_value[t0] - a.value[t0]
    assert torch.allclose(a.advantage[t0], expected)


def test_lam0_is_td_error():
    buf = make_buf()
    compute_advantages(buf, lam=0.0)
    td = buf.reward + buf.discount * buf.next_value - buf.value
    assert torch.allclose(buf.advantage, td)


def test_reward_scale():
    s = 0.01
    a, b = make_buf(), make_buf()
    raw = a.reward.clone()
    compute_advantages(a, lam=0.9, reward_scale=s)
    b.reward.mul_(s)
    compute_advantages(b, lam=0.9)
    assert torch.allclose(a.advantage, b.advantage, atol=1e-6)
    assert torch.equal(a.reward, raw)
    compute_advantages(a, lam=1.0, reward_scale=s)
    assert torch.allclose(a.advantage, mc_reference(a, s), atol=1e-5)


def test_return_is_advantage_plus_value():
    buf = make_buf()
    compute_advantages(buf, lam=0.95)
    assert torch.allclose(buf.ret, buf.advantage + buf.value)
    assert torch.equal(buf.flat()["return"], buf.ret.reshape(-1))


def test_no_priv():
    buf = make_buf(store_priv=False)
    assert buf.priv is None
    assert set(buf.flat()) == KEYS
    assert set(next(buf.minibatches(4))) == KEYS
    assert set(buf.sample(3)) == KEYS


def test_priv_round_trip():
    buf = RolloutBuffer(T, N, C, store_priv=True)
    privs = torch.rand(T, N, C, PRIV_DIM)
    z = torch.zeros(N)
    for t in range(T):
        buf.add(t, torch.zeros(N, C, ACTOR_DIM), privs[t], torch.zeros(N, dtype=torch.int64),
                z, z, z, z, torch.zeros(N, dtype=torch.bool), z)
    flat = buf.flat()
    assert set(flat) == KEYS | {"priv"}
    assert torch.equal(flat["priv"], privs.reshape(T * N, C, PRIV_DIM))
    assert flat["priv"].dtype == torch.float32


def test_dtypes_and_shapes():
    buf = make_buf(store_priv=True)
    flat = buf.flat()
    assert flat["actor"].shape == (T * N, C, ACTOR_DIM)
    assert flat["action"].dtype == torch.int64
    assert buf.trunc.dtype == torch.bool
    for k in ("logp", "value", "advantage", "return"):
        assert flat[k].shape == (T * N,) and flat[k].dtype == torch.float32


def test_minibatches_cover_once():
    buf = make_buf(store_priv=True)
    size = 5
    batches = list(buf.minibatches(size, generator=torch.Generator().manual_seed(1)))
    assert [len(b["logp"]) for b in batches] == [5, 5, 2]
    seen = torch.cat([b["logp"] for b in batches]).long()
    assert sorted(seen.tolist()) == list(range(T * N))
    flat = buf.flat()
    for b in batches:
        assert set(b) == KEYS | {"priv"}
        assert len({v.shape[0] for v in b.values()}) == 1
        idx = b["logp"].long()
        for k, v in b.items():
            assert torch.equal(v, flat[k][idx])


def test_minibatches_reproducible():
    buf = make_buf()
    run = lambda: [b["logp"] for b in buf.minibatches(4, generator=torch.Generator().manual_seed(7))]
    assert all(torch.equal(x, y) for x, y in zip(run(), run()))


def test_sample():
    buf = make_buf()
    s = buf.sample(7, generator=torch.Generator().manual_seed(0))
    assert len(set(s["logp"].tolist())) == 7
    assert len(buf.sample(T * N)["logp"]) == T * N
    with pytest.raises(ValueError):
        buf.sample(T * N + 1)


def test_realistic_magnitudes():
    gamma, steps = 1 - 1 / 4096, 512
    buf = RolloutBuffer(steps, 1, C, store_priv=False)
    g = torch.Generator().manual_seed(0)
    z = torch.zeros(1)
    for t in range(steps):
        dt = torch.randint(1, 4, (1,), generator=g).float()
        buf.add(t, torch.zeros(1, C, ACTOR_DIM), None, torch.zeros(1, dtype=torch.int64), z, z,
                -gamma ** dt, gamma ** dt, torch.zeros(1, dtype=torch.bool), z)
    compute_advantages(buf, lam=1.0, reward_scale=1 - gamma)
    assert torch.isfinite(buf.advantage).all()
    assert -1.0 <= buf.advantage[0].item() <= -0.05
    assert (buf.advantage <= 0).all()
