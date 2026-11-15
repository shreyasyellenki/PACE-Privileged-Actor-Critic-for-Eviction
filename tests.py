"""Tests for the cache simulator.

Run:  python tests.py        (no dependencies beyond numpy)
  or: python -m pytest tests.py

Sections:
  1. Traces            next_use, split, save/load, generator
  2. API contract      shapes, dtypes, return types, read-only state, errors
  3. Correctness       LRU vs reference, Belady vs brute force, stats accounting
  4. Project goals     no future leak to the actor, reward signal, past-only room to learn (ARC),
                       priv features, history features
  5. VecCacheEnv       batching, auto-reset, seeding
"""
import copy
import itertools
import os
import tempfile
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from sim.cache_env import ACTOR_DIM, PRIV_DIM, CacheEnv, VecCacheEnv
from sim.policies import ARC, POLICIES, belady, evaluate, lru, random_policy, run_episode, target_miss_ratio
from sim.traces import Trace, compute_next_use, load_trace, make_trace, save_trace

C = 16  # small cache for fast tests


def small_trace(reqs, cache_size=C) -> Trace:
    """Trace whose TRAIN split is exactly `reqs` (padding with unique pages fills the eval split)."""
    reqs = np.asarray(reqs, dtype=np.int64)
    n_pad = len(reqs) // 4 + 1
    pad = np.arange(n_pad) + reqs.max() + 1_000_000
    full = np.concatenate([reqs, pad])
    while int(len(full) * 0.8) < len(reqs):
        full = np.concatenate([full, full[-1:] + 1])
    return Trace(full, compute_next_use(full), cache_size, 0)


def gen_trace(n=60_000, cache_size=C, seed=0) -> Trace:
    return make_trace(n, cache_size, seed)


def run_random(env, seed=0):
    """Step with random actions until truncated; returns list of (obs, reward, term, trunc, info)."""
    rng = np.random.default_rng(seed)
    out, trunc = [], False
    while not trunc:
        res = env.step(int(rng.integers(env.cache_size)))
        out.append(res)
        trunc = res[3]
    return out


# =============================================================================
# 1. Traces
# =============================================================================

def test_next_use_matches_brute_force():
    rng = np.random.default_rng(0)
    reqs = rng.integers(0, 10, size=300)
    nxt = compute_next_use(reqs)
    for t in range(len(reqs)):
        later = [j for j in range(t + 1, len(reqs)) if reqs[j] == reqs[t]]
        assert nxt[t] == (later[0] if later else len(reqs))


def test_split_ranges_cover_trace_without_overlap():
    tr = gen_trace(10_000)
    (a, b), (c, d) = tr.split_range("train"), tr.split_range("eval")
    assert a == 0 and b == c and d == len(tr) and b == 8_000


def test_save_load_roundtrip():
    tr = gen_trace(5_000)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.npz")
        save_trace(path, tr)
        tr2 = load_trace(path)
    assert np.array_equal(tr.reqs, tr2.reqs) and np.array_equal(tr.next_use, tr2.next_use)
    assert (tr.cache_size, tr.seed) == (tr2.cache_size, tr2.seed)


def test_generator_deterministic_and_large_footprint():
    a, b, c = gen_trace(50_000, seed=1), gen_trace(50_000, seed=1), gen_trace(50_000, seed=2)
    assert np.array_equal(a.reqs, b.reqs) and not np.array_equal(a.reqs, c.reqs)
    assert len(a) == 50_000
    assert len(np.unique(a.reqs)) >= 10 * C, "footprint must be >= 10x cache size"


# =============================================================================
# 2. API contract
# =============================================================================

def test_reset_returns_obs_and_info_at_a_full_cache_miss():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    obs, info = env.reset(seed=0)
    assert set(obs) == {"actor", "priv"}
    assert obs["actor"].shape == (C, ACTOR_DIM) and obs["actor"].dtype == np.float32
    assert obs["priv"].shape == (C, PRIV_DIM) and obs["priv"].dtype == np.float32
    assert "start" in info
    assert (env.slot_page >= 0).all(), "every slot must hold a page at a step"
    assert len(set(env.slot_page.tolist())) == C, "no page cached twice"
    assert env.trace.reqs[env.t] not in set(env.slot_page.tolist()), "current request must be a miss"


def test_step_return_types_and_info_keys():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    obs, reward, term, trunc, info = env.step(0)
    assert isinstance(reward, float) and term is False and isinstance(trunc, bool)
    assert {"dt", "discount", "hits"} <= set(info)
    assert obs["actor"].shape == (C, ACTOR_DIM)


def test_every_step_is_a_full_cache_miss_with_valid_obs():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    for obs, _, _, trunc, _ in run_random(env):
        assert np.isfinite(obs["actor"]).all() and np.isfinite(obs["priv"]).all()
        if not trunc:
            assert env.trace.reqs[env.t] not in set(env.slot_page.tolist())


def test_reward_and_discount_follow_the_spec():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    for _, reward, _, trunc, info in run_random(env):
        assert info["dt"] >= 1
        assert np.isclose(info["discount"], env.gamma ** info["dt"])
        if trunc:
            assert reward == 0.0
        else:
            assert np.isclose(reward, -info["discount"])


def test_episode_ends_truncated_with_stats_and_step_after_end_raises():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    steps = run_random(env)
    assert all(not s[2] for s in steps), "terminated must always be False"
    assert all(not s[3] for s in steps[:-1]) and steps[-1][3], "only the last step is truncated"
    ep = steps[-1][4]["episode"]
    assert {"hits", "misses", "requests", "miss_ratio", "steps"} <= set(ep)
    try:
        env.step(0)
        raise AssertionError("step after the end should raise")
    except RuntimeError:
        pass


def test_state_arrays_are_read_only():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    for name in ("slot_page", "last_access", "insert_time", "hits", "total_requests", "reuse_gap", "slot_next"):
        try:
            getattr(env, name)[0] = 123
            raise AssertionError(f"{name} should be read-only")
        except ValueError:
            pass


def test_invalid_inputs_raise():
    tr = gen_trace()
    env = CacheEnv(tr, C, episode_len=5_000)
    env.reset(seed=0)
    for bad in (-1, C):
        try:
            env.step(bad)
            raise AssertionError("out-of-range slot should raise")
        except IndexError:
            pass
    try:
        env.reset(start=len(tr))
        raise AssertionError("start outside the split should raise")
    except ValueError:
        pass
    try:
        CacheEnv(tr, C, episode_len=len(tr))
        raise AssertionError("episode_len longer than the split should raise")
    except ValueError:
        pass


def test_reset_seed_and_start_are_reproducible():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    o1, i1 = env.reset(seed=3)
    o2, i2 = env.reset(seed=3)
    assert i1["start"] == i2["start"] and np.array_equal(o1["actor"], o2["actor"])
    o3, i3 = env.reset(start=1234)
    assert i3["start"] == 1234


def test_eval_starts_fixed_and_inside_eval_split():
    tr = gen_trace()
    env = CacheEnv(tr, C, episode_len=2_000, split="eval")
    s1, s2 = env.eval_starts(8, seed=0), env.eval_starts(8, seed=0)
    lo, hi = tr.split_range("eval")
    assert s1 == s2 and len(s1) == 8
    assert all(lo <= s <= hi - 2_000 for s in s1)


def test_advance_matches_step():
    """The fast path for baselines must behave exactly like step()."""
    tr = gen_trace()
    a, b = CacheEnv(tr, C, episode_len=5_000), CacheEnv(tr, C, episode_len=5_000)
    a.reset(start=100)
    b.reset(start=100)
    trunc = False
    while not trunc:
        slot = lru(a)
        _, r1, _, trunc, info = a.step(slot)
        r2, dt2, trunc2 = b.advance(slot)
        assert (r1, info["dt"], trunc) == (r2, dt2, trunc2)
    assert a.episode_stats() == b.episode_stats()


# =============================================================================
# 3. Correctness
# =============================================================================

def reference_lru_misses(reqs, cap):
    """Simple OrderedDict LRU. Counts hits/misses only once the cache is full (like the env)."""
    cache, hits, misses = OrderedDict(), 0, 0
    for p in reqs:
        full = len(cache) == cap
        if p in cache:
            cache.move_to_end(p)
            hits += full
        elif not full:
            cache[p] = True
        else:
            cache.popitem(last=False)
            cache[p] = True
            misses += 1
    return hits, misses


def test_lru_matches_ordereddict_reference():
    rng = np.random.default_rng(0)
    for trial in range(5):
        reqs = rng.integers(0, 40, size=2_000)
        tr = small_trace(reqs, cache_size=8)
        env = CacheEnv(tr, 8, episode_len=len(reqs))
        stats = run_episode(env, lru, start=0)
        hits, misses = reference_lru_misses(reqs, 8)
        assert (stats["hits"], stats["misses"]) == (hits, misses), trial


def brute_force_min_misses(reqs, cap):
    """Minimum counted misses over ALL eviction sequences (exhaustive search)."""
    reqs = tuple(int(r) for r in reqs)

    @lru_cache(maxsize=None)
    def solve(t, cache):
        if t == len(reqs):
            return 0
        p = reqs[t]
        if p in cache:
            return solve(t + 1, cache)
        if len(cache) < cap:
            return solve(t + 1, cache | {p})
        return 1 + min(solve(t + 1, (cache - {q}) | {p}) for q in cache)

    return solve(0, frozenset())


def test_belady_is_optimal_on_tiny_traces():
    rng = np.random.default_rng(1)
    checked = 0
    while checked < 30:
        cap = int(rng.integers(2, 4))
        reqs = rng.integers(0, 6, size=14)
        if len(set(reqs.tolist())) <= cap:
            continue
        # the env needs at least one decision; skip traces where the cache never fills before a miss
        tr = small_trace(reqs, cache_size=cap)
        env = CacheEnv(tr, cap, episode_len=len(reqs))
        try:
            stats = run_episode(env, belady, start=0)
        except RuntimeError:
            continue
        assert stats["misses"] == brute_force_min_misses(reqs, cap), reqs
        checked += 1


def test_belady_beats_every_baseline():
    tr = gen_trace(80_000)
    res = {name: evaluate(tr, C, p, n_episodes=3, episode_len=5_000) for name, p in POLICIES.items()}
    for name, mr in res.items():
        assert res["belady"] <= mr + 1e-12, (name, res)


def test_stats_accounting():
    """hits + misses = counted requests; each step is one counted miss."""
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    _, info = env.reset(seed=0)
    steps = run_random(env)
    ep = steps[-1][4]["episode"]
    assert ep["hits"] + ep["misses"] == ep["requests"] <= env.episode_len
    assert ep["misses"] == ep["steps"] == len(steps)
    assert sum(s[4]["hits"] for s in steps) <= ep["hits"]  # (hits before the first step are counted too)
    assert np.isclose(ep["miss_ratio"], ep["misses"] / ep["requests"])


# =============================================================================
# 4. Project goals
# =============================================================================

def test_actor_obs_contains_no_future_information():
    """Two traces with the same past but different futures: actor obs identical, priv differs."""
    tr_a = gen_trace()
    env_a = CacheEnv(tr_a, C, episode_len=5_000)
    obs_a, info = env_a.reset(start=500)
    t0 = env_a.t

    reqs_b = tr_a.reqs.copy()
    reqs_b[t0 + 1:] = np.arange(len(reqs_b) - t0 - 1) + 10_000_000   # completely different future
    tr_b = Trace(reqs_b, compute_next_use(reqs_b), C, 0)
    env_b = CacheEnv(tr_b, C, episode_len=5_000)
    obs_b, _ = env_b.reset(start=500)

    assert env_b.t == t0
    assert np.array_equal(obs_a["actor"], obs_b["actor"]), "actor obs must not depend on the future"
    assert not np.array_equal(obs_a["priv"], obs_b["priv"]), "priv must reflect the future"
    assert (obs_b["priv"][:, 1] == 1).all(), "no cached page is ever reused in trace B -> all dead"


def test_priv_features_match_definition():
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        priv, t, H = obs["priv"], env.t, env.horizon
        d = env.slot_next - t
        assert ((priv[:, 0] >= 0) & (priv[:, 0] <= 1)).all()
        assert np.array_equal(priv[:, 1] == 1, d > H)
        assert int(np.argmax(priv[:, 2])) == belady(env), "rank 1 must be Belady's choice"
        assert np.isclose(priv[:, 2].max(), 1.0) and np.isclose(priv[:, 2].min(), 0.0)
        obs, _, _, trunc, _ = env.step(lru(env))
        if trunc:
            break


def test_actor_features_match_definition():
    """actor = log1p(raw) / log1p(4C), on priv's scale, and the scale depends only on C."""
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    obs, _ = env.reset(seed=0)
    scale = np.log1p(4 * C)
    for _ in range(50):
        t = env.t
        raw = np.stack([t - env.last_access, t - env.insert_time, env.hits,
                        env.total_requests, env.reuse_gap], axis=1)
        assert np.allclose(obs["actor"], np.log1p(raw) / scale, atol=1e-6)
        assert (obs["actor"] >= 0).all()
        obs, _, _, trunc, _ = env.step(lru(env))
        if trunc:
            break
    # neither the priv horizon nor the episode length changes what the actor sees
    a = CacheEnv(gen_trace(), C, episode_len=5_000).reset(start=500)[0]["actor"]
    b = CacheEnv(gen_trace(), C, episode_len=6_000, horizon=10 * C).reset(start=500)[0]["actor"]
    assert np.array_equal(a, b)


def test_reward_depends_on_the_action():
    """Guards against the constant -1 trap: a good eviction must never get a worse reward than a bad one,
    and must be strictly better in some states."""
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    strictly_better = 0
    for _ in range(200):
        good, bad = copy.deepcopy(env), copy.deepcopy(env)
        r_good = good.step(belady(good))[1]
        r_bad = bad.step(int(np.argmin(bad.slot_next)))[1]     # evict the page needed soonest
        assert r_good >= r_bad
        strictly_better += r_good > r_bad
        if env.step(random_policy(env))[3]:
            break
    assert strictly_better > 0


def test_return_equals_discounted_future_misses():
    """G_k = r_k + discount_k * G_{k+1} must equal -sum_j gamma^(t_j - t_k) over later misses."""
    env = CacheEnv(gen_trace(), C, episode_len=3_000)
    env.reset(seed=0)
    times, rewards, discounts, trunc = [], [], [], False
    while not trunc:
        times.append(env.t)
        _, r, _, trunc, info = env.step(lru(env))
        rewards.append(r)
        discounts.append(info["discount"])
    G = 0.0
    for r, d in zip(reversed(rewards), reversed(discounts)):
        G = r + d * G
    direct = -sum(env.gamma ** (tj - times[0]) for tj in times[1:])
    assert np.isclose(G, direct)


def test_better_policy_gets_higher_return():
    """The RL objective must rank policies like miss ratio does: Belady > LRU on the same window."""
    tr = gen_trace()
    returns = {}
    for name, pol in (("belady", belady), ("lru", lru)):
        env = CacheEnv(tr, C, episode_len=5_000)
        env.reset(start=1000)
        G, disc, trunc = 0.0, 1.0, False
        while not trunc:
            _, r, _, trunc, info = env.step(pol(env))
            G += disc * r
            disc *= info["discount"]
        returns[name] = G
    assert returns["belady"] > returns["lru"]


def test_past_only_room_to_learn_at_project_cache_sizes():
    """The question is whether a PAST-ONLY policy can beat LRU (Belady sees the future, our actor
    can't). ARC must clearly beat LRU, and Belady must still be below ARC, at every cache size."""
    for cs in (64, 256, 1024):
        tr = make_trace(250_000, cs, seed=0)
        kw = dict(n_episodes=2, episode_len=20_000)
        mr_lru, mr_arc, mr_bel = (evaluate(tr, cs, p, **kw) for p in (lru, ARC(), belady))
        assert mr_lru - mr_arc > 0.04, (cs, mr_lru, mr_arc)
        assert mr_arc - mr_bel > 0.02, (cs, mr_arc, mr_bel)
        target = target_miss_ratio(mr_lru, mr_arc)
        assert mr_arc < target < mr_lru


def test_arc_lists_stay_in_sync_with_the_cache():
    """ARC's own view (T1 + T2) must equal the env's cache contents after every decision,
    and its ghost lists must respect ARC's size bounds."""
    env = CacheEnv(gen_trace(), C, episode_len=5_000)
    env.reset(seed=0)
    arc = ARC()
    arc.reset(env)
    trunc = False
    while not trunc:
        slot = arc(env)
        assert set(arc.T1) | set(arc.T2) == set(env.slot_page.tolist()) - {int(env.slot_page[slot])} | {int(env.trace.reqs[env.t])}
        assert len(arc.T1) + len(arc.B1) <= C and len(arc.T1) + len(arc.T2) + len(arc.B1) + len(arc.B2) <= 2 * C
        assert 0 <= arc.p <= C
        _, _, _, trunc, _ = env.step(slot)


def test_arc_resists_scans_unlike_lru():
    """Classic ARC property: a small hot set mixed with one-time scans. ARC keeps the hot set."""
    rng = np.random.default_rng(0)
    hot, segs, nxt = np.arange(C), [], 10_000
    for _ in range(400):
        if rng.random() < 0.3:
            L = int(rng.integers(C, 3 * C))
            segs.append(np.arange(nxt, nxt + L))
            nxt += L
        else:
            segs.append(rng.choice(hot, size=int(rng.integers(C, 4 * C))))
    tr = small_trace(np.concatenate(segs))
    lo, hi = tr.split_range("train")
    kw = dict(start=0, seed=0)
    mr_lru = run_episode(CacheEnv(tr, C, episode_len=hi), lru, **kw)["miss_ratio"]
    mr_arc = run_episode(CacheEnv(tr, C, episode_len=hi), ARC(), **kw)["miss_ratio"]
    assert mr_arc < mr_lru - 0.05, (mr_arc, mr_lru)


def test_history_features_match_the_trace():
    """total_requests and reuse_gap are past-only and must match a direct count over the trace."""
    tr = gen_trace()
    env = CacheEnv(tr, C, episode_len=5_000)
    env.reset(seed=0)
    reqs = tr.reqs
    for _ in range(100):
        for s in range(C):
            page, ins = int(env.slot_page[s]), int(env.insert_time[s])
            past = np.flatnonzero(reqs[env.start:env.t] == page) + env.start
            assert env.total_requests[s] == len(past)
            before = past[past < ins]
            expected_gap = ins - before[-1] if len(before) else ins - env.start + 1
            assert env.reuse_gap[s] == expected_gap
        if env.step(random_policy(env))[3]:
            break


# =============================================================================
# 5. VecCacheEnv
# =============================================================================

def test_vec_env_shapes_and_types():
    venv = VecCacheEnv(gen_trace(), C, n_envs=4, seed=0, episode_len=2_000)
    obs, infos = venv.reset()
    assert obs["actor"].shape == (4, C, ACTOR_DIM) and obs["priv"].shape == (4, C, PRIV_DIM)
    assert len(infos) == 4
    obs, rew, term, trunc, infos = venv.step(np.zeros(4, dtype=int))
    assert rew.shape == (4,) and rew.dtype == np.float32
    assert term.dtype == bool and not term.any() and trunc.shape == (4,)


def test_vec_env_envs_differ_and_seeds_are_reproducible():
    tr = gen_trace()
    starts = lambda seed: [i["start"] for i in VecCacheEnv(tr, C, 4, seed=seed, episode_len=2_000).reset()[1]]
    assert len(set(starts(0))) == 4, "envs must start at different points"
    assert starts(0) == starts(0) and starts(0) != starts(1)


def test_vec_env_auto_reset():
    venv = VecCacheEnv(gen_trace(), C, n_envs=3, seed=0, episode_len=1_000)
    venv.reset()
    rng = np.random.default_rng(0)
    seen = 0
    for _ in range(5_000):
        obs, _, _, trunc, infos = venv.step(rng.integers(C, size=3))
        for i in np.flatnonzero(trunc):
            assert "final_obs" in infos[i] and "episode" in infos[i]
            assert infos[i]["final_obs"]["actor"].shape == (C, ACTOR_DIM)
            assert not np.array_equal(infos[i]["final_obs"]["actor"], obs["actor"][i]), "obs must be a new episode"
            seen += 1
        if seen >= 3:
            break
    assert seen >= 3


# =============================================================================

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
