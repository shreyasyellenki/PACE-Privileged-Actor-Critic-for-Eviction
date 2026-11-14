"""Baseline eviction policies: Random, LRU, LFU, ARC, Belady.

A policy is a function policy(env) -> slot. It reads env's read-only state arrays.
A stateful policy (ARC) also has reset(env), which run_episode calls after env.reset().

Roles in the experiment:
  LRU    - simple past-only reference
  ARC    - strong past-only reference: shows how much a past-only agent CAN improve on LRU
  Belady - optimal, uses the future: an upper bound no past-only policy can reach
  Target miss ratio = midpoint between LRU and ARC (see target_miss_ratio).

Usage:
    stats = run_episode(env, lru, start=s)
    mr = evaluate(trace, cache_size=64, policy=belady)   # mean eval miss ratio
"""
from collections import OrderedDict
from typing import Callable

import numpy as np

from sim.cache_env import CacheEnv
from sim.traces import Trace

Policy = Callable[[CacheEnv], int]


def random_policy(env: CacheEnv) -> int:
    """Random slot (uses env.rng)."""
    return int(env.rng.integers(env.cache_size))


def lru(env: CacheEnv) -> int:
    """Smallest last_access."""
    return int(np.argmin(env.last_access))


def lfu(env: CacheEnv) -> int:
    """Fewest requests this episode (kept across evictions); ties broken by LRU."""
    return int(np.lexsort((env.last_access, env.total_requests))[0])


def belady(env: CacheEnv) -> int:
    """Largest slot_next (optimal). Uses future info: reference only."""
    return int(np.argmax(env.slot_next))


class ARC:
    """Adaptive Replacement Cache (Megiddo & Modha, FAST 2003). Past-only.

    Keeps two LRU lists of cached pages (T1: seen once recently, T2: seen at least twice) and
    two "ghost" lists of recently evicted pages (B1, B2). A hit in a ghost list shifts the
    target size p of T1, so ARC adapts between recency and frequency.

    The env only calls a policy on decisions, so ARC replays every request since its last
    call (hits and cold fills) to keep its lists equal to the cache contents.
    """

    def reset(self, env: CacheEnv) -> None:
        self.c = env.cache_size
        self.p = 0.0
        self.T1, self.T2, self.B1, self.B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
        self.next_t = env.start

    def __call__(self, env: CacheEnv) -> int:
        for x in env.trace.reqs[self.next_t:env.t].tolist():   # requests the env handled itself
            if x in self.T1:
                del self.T1[x]
                self.T2[x] = None
            elif x in self.T2:
                self.T2.move_to_end(x)
            else:                                               # cold fill
                self.T1[x] = None
        victim = self._miss(int(env.trace.reqs[env.t]))
        self.next_t = env.t + 1
        return int(np.flatnonzero(env.slot_page == victim)[0])

    def _miss(self, x: int) -> int:
        """ARC's handling of a miss on x with a full cache. Returns the evicted page."""
        T1, T2, B1, B2, c = self.T1, self.T2, self.B1, self.B2, self.c
        if x in B1:                                   # recency was undervalued: grow T1
            self.p = min(self.p + max(len(B2) / len(B1), 1), c)
            victim = self._replace(x)
            del B1[x]
            T2[x] = None
        elif x in B2:                                 # frequency was undervalued: shrink T1
            self.p = max(self.p - max(len(B1) / len(B2), 1), 0)
            victim = self._replace(x)
            del B2[x]
            T2[x] = None
        else:                                         # brand-new page
            if len(T1) + len(B1) == c:
                if len(T1) < c:
                    B1.popitem(last=False)
                    victim = self._replace(x)
                else:
                    victim, _ = T1.popitem(last=False)
            else:
                if len(T1) + len(T2) + len(B1) + len(B2) >= 2 * c:
                    B2.popitem(last=False)
                victim = self._replace(x)
            T1[x] = None
        return victim

    def _replace(self, x: int) -> int:
        """Evict the LRU page of T1 or T2 (into its ghost list). Returns the evicted page."""
        if self.T1 and (len(self.T1) > self.p or (x in self.B2 and len(self.T1) == self.p) or not self.T2):
            victim, _ = self.T1.popitem(last=False)
            self.B1[victim] = None
        else:
            victim, _ = self.T2.popitem(last=False)
            self.B2[victim] = None
        return victim


POLICIES: dict[str, Policy] = {"random": random_policy, "lru": lru, "lfu": lfu, "arc": ARC(), "belady": belady}


def run_episode(env: CacheEnv, policy: Policy, start: int | None = None, seed: int | None = None) -> dict:
    """Run one episode with env.advance (no observations). Returns the "episode" stats dict."""
    env.reset(seed=seed, start=start)
    if hasattr(policy, "reset"):
        policy.reset(env)
    truncated = False
    while not truncated:
        _, _, truncated = env.advance(policy(env))
    return env.episode_stats()


def evaluate(trace: Trace, cache_size: int, policy: Policy, n_episodes: int = 8,
             seed: int = 0, **env_kwargs) -> float:
    """Mean miss ratio over the fixed eval windows (env.eval_starts). Same windows the agent is
    evaluated on, so numbers are directly comparable."""
    env_kwargs.setdefault("split", "eval")
    env = CacheEnv(trace, cache_size, **env_kwargs)
    starts = env.eval_starts(n_episodes, seed)
    return float(np.mean([run_episode(env, policy, start=s, seed=seed + k)["miss_ratio"]
                          for k, s in enumerate(starts)]))


def target_miss_ratio(lru_miss_ratio: float, arc_miss_ratio: float) -> float:
    """Target for "steps to target": midpoint between LRU and ARC. Reachable by a past-only policy
    (ARC gets there), unlike targets based on Belady."""
    return (lru_miss_ratio + arc_miss_ratio) / 2
