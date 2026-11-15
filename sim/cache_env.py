"""Cache simulator + RL environment (one step per eviction decision).

Guarantees the agent/metrics code can rely on:
  1. A step happens only on a miss with a FULL cache, so every slot holds a page.
     -> obs always has shape [C, F]; no padding, no action masks; every action 0..C-1 is legal.
  2. Slot order carries no meaning. Networks should treat slots as a set (per-slot MLP + pooling).
  3. obs ALWAYS contains both "actor" and "priv" (for both critic types). The training code
     decides who sees what. This keeps one code path and allows paired variance comparisons.
  4. The trace never depends on actions, so "priv" is valid input for a baseline (Mao et al.).
  5. Episodes end only by running out of requests -> always truncated, never terminated.
     PPO should bootstrap from the final obs: target = reward + discount * V(final_obs).

Single env:
    env = CacheEnv(trace, cache_size=64, split="train")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(slot)

Batched (for PPO):
    venv = VecCacheEnv(trace, cache_size=64, n_envs=16, seed=0)
    obs, infos = venv.reset()                        # obs["actor"]: [N, C, ACTOR_DIM]
    obs, rew, term, trunc, infos = venv.step(acts)   # acts: int array [N]
"""
import numpy as np

from sim.traces import Trace

# Feature layout. Import these in networks instead of hard-coding sizes.
#
# Actor features (past only; actor + both critics). All are log1p(x) / log1p(4C):
#   recency         t - last_access     how long since the page was used (LRU signal)
#   age             t - insert_time     how long it has been cached (old + no hits = junk)
#   frequency       hits                hits since insertion (resets on eviction)
#   total_requests  total_requests      requests this episode, kept across evictions (popular vs scan)
#   reuse_gap       reuse_gap           gap before the request that inserted it (fast returners return fast)
# Dividing by log1p(4C) (the same scale as priv's next_use_dist) puts past and future features on a
# similar scale (raw log1p values are ~4-7 vs priv's [0, 1], which slows learning to use priv).
# Values are >= 0 and usually <= ~1.6 (1 = 4C requests); not clipped, so no information is lost.
# The scale depends only on C, never on `horizon` or episode_len, so the actor's inputs are fixed.
ACTOR_FEATURES = ("recency", "age", "frequency", "total_requests", "reuse_gap")
#
# Privileged features (future; privileged critic ONLY). d = slot_next - t, H = horizon:
#   next_use_dist   log1p(min(d,H))/log1p(H)  how soon the page is needed (0 = now, 1 = beyond H)
#   dead            d > H                     not needed within the horizon: free to evict
#   belady_rank     rank(d) / (C-1)           1 = needed last = the page Belady would evict
PRIV_FEATURES = ("next_use_dist", "dead", "belady_rank")
ACTOR_DIM = len(ACTOR_FEATURES)
PRIV_DIM = len(PRIV_FEATURES)


def actor_scale(cache_size: int) -> float:
    """Divisor for the actor features: log1p(4C)."""
    return float(np.log1p(4 * cache_size))

DEFAULT_GAMMA = 1 - 1 / 4096  # per REQUEST, same for every cache size


def _read_only(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.flags.writeable = False
    return v


class CacheEnv:
    """One cache, one episode at a time.

    Observation (dict of float32 numpy arrays):
        obs["actor"]: [C, ACTOR_DIM]  past info only   -> actor and both critics   (log1p(x) / log1p(4C))
        obs["priv"]:  [C, PRIV_DIM]   future info      -> privileged critic ONLY  ([0, 1])

    Reward and discounting (time measured in requests, not steps):
        dt       = requests from this step's miss to the next miss
        reward   = -gamma ** dt   (the next miss, discounted back to now)
        discount = gamma ** dt    (multiply the next value / GAE term by this)
        If the window ends before another miss: reward = 0, dt = requests left, truncated = True.

    info from step():
        "dt": int, "discount": float, "hits": int (hits during this step)
        on the last step only: "episode": {"hits", "misses", "requests", "miss_ratio", "steps"}
        (misses while filling the empty cache are not counted)

    Read-only state (numpy arrays [C]; writing to them raises):
        slot_page, last_access, insert_time, hits, total_requests, reuse_gap,
        slot_next (future info: Belady only)
        total_requests: requests to the page since the episode started (kept across evictions)
        reuse_gap: requests between the page's previous request and the one that inserted it
                   (never seen this episode -> insert_time - start + 1, a lower bound)
    t: index of the current request (at a step, reqs[t] is the page that just missed).
    start: index where the current episode started.
    """

    def __init__(self, trace: Trace, cache_size: int, episode_len: int = 20_000,
                 split: str = "train", gamma: float = DEFAULT_GAMMA, horizon: int | None = None):
        """horizon H caps next-use distances in "priv"; default 4 * cache_size."""
        self.trace = trace
        self.cache_size = cache_size
        self.episode_len = episode_len
        self.split = split
        self.gamma = gamma
        self.horizon = horizon or 4 * cache_size
        self._actor_scale = actor_scale(cache_size)
        self.rng = np.random.default_rng()  # also used by the Random baseline

        self._lo, self._hi = trace.split_range(split)
        if self._hi - self._lo < episode_len:
            raise ValueError(f"{split} split has {self._hi - self._lo} requests < episode_len={episode_len}")
        self._reqs = trace.reqs.tolist()      # Python lists: much faster than numpy in the hit loop
        self._next = trace.next_use.tolist()

        C = cache_size
        self._slot_page = np.full(C, -1, dtype=np.int64)
        self._last_access = np.zeros(C, dtype=np.int64)
        self._insert_time = np.zeros(C, dtype=np.int64)
        self._hits = np.zeros(C, dtype=np.int64)
        self._total = np.zeros(C, dtype=np.int64)
        self._reuse_gap = np.zeros(C, dtype=np.int64)
        self._slot_next = np.zeros(C, dtype=np.int64)
        self.slot_page = _read_only(self._slot_page)
        self.last_access = _read_only(self._last_access)
        self.insert_time = _read_only(self._insert_time)
        self.hits = _read_only(self._hits)
        self.total_requests = _read_only(self._total)
        self.reuse_gap = _read_only(self._reuse_gap)
        self.slot_next = _read_only(self._slot_next)

        self._page_slot: dict[int, int] = {}
        self._count: dict[int, int] = {}      # evicted pages: requests so far this episode
        self._last_seen: dict[int, int] = {}  # evicted pages: time of last request
        self._n_filled = 0
        self.t = 0
        self.start = 0
        self._end = 0
        self._done = True
        self._ep_hits = self._ep_misses = self._ep_steps = 0

    # ------------------------------------------------------------------ public API

    def reset(self, seed: int | None = None, start: int | None = None) -> tuple[dict, dict]:
        """Start an episode and run to the first step.

        seed:  reseeds self.rng (episode start + Random baseline).
        start: fixed start index (for evaluation); default = random start in the split.
        Returns (obs, info).
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        last_start = self._hi - self.episode_len
        if start is None:
            start = int(self.rng.integers(self._lo, last_start + 1))
        elif not self._lo <= start <= last_start:
            raise ValueError(f"start={start} outside [{self._lo}, {last_start}] for split {self.split!r}")

        self._slot_page.fill(-1)
        for a in (self._last_access, self._insert_time, self._hits, self._total, self._reuse_gap, self._slot_next):
            a.fill(0)
        self._page_slot.clear()
        self._count.clear()
        self._last_seen.clear()
        self._n_filled = 0
        self.start = start
        self.t, self._end = start, start + self.episode_len
        self._ep_hits = self._ep_misses = self._ep_steps = 0
        self._done = False

        _, missed = self._advance()
        if not missed:
            raise RuntimeError("episode ended before the first decision; increase episode_len")
        return self.observe(), {"start": start}

    def step(self, slot: int) -> tuple[dict, float, bool, bool, dict]:
        """Evict `slot`, insert the missed page, run to the next step.
        Returns (obs, reward, terminated, truncated, info). terminated is always False."""
        reward, dt, truncated, hits = self._step(slot)
        info = {"dt": dt, "discount": self.gamma ** dt, "hits": hits}
        if truncated:
            info["episode"] = self.episode_stats()
        return self.observe(), reward, False, truncated, info

    def advance(self, slot: int) -> tuple[float, int, bool]:
        """Same as step() but builds no observation (fast path for baselines).
        Returns (reward, dt, truncated)."""
        reward, dt, truncated, _ = self._step(slot)
        return reward, dt, truncated

    def observe(self) -> dict:
        """Current observation {"actor": [C, ACTOR_DIM], "priv": [C, PRIV_DIM]}."""
        t, C, H = self.t, self.cache_size, self.horizon
        actor = np.stack([np.log1p(t - self._last_access),
                          np.log1p(t - self._insert_time),
                          np.log1p(self._hits),
                          np.log1p(self._total),
                          np.log1p(self._reuse_gap)], axis=1) / self._actor_scale
        actor = actor.astype(np.float32)

        d = self._slot_next - t
        rank = np.argsort(np.argsort(d, kind="stable"), kind="stable") / max(C - 1, 1)
        priv = np.stack([np.log1p(np.minimum(d, H)) / np.log1p(H),
                         (d > H).astype(np.float64),
                         rank], axis=1).astype(np.float32)
        return {"actor": actor, "priv": priv}

    def episode_stats(self) -> dict:
        """Counted (post-fill) stats of the current episode so far."""
        req = self._ep_hits + self._ep_misses
        return {"hits": self._ep_hits, "misses": self._ep_misses, "requests": req,
                "miss_ratio": self._ep_misses / req if req else 0.0, "steps": self._ep_steps}

    def eval_starts(self, n: int, seed: int = 0) -> list[int]:
        """n fixed, reproducible start indices in this env's split. Use the same list for every
        policy and checkpoint so evaluations are comparable."""
        rng = np.random.default_rng(seed)
        return sorted(int(s) for s in rng.integers(self._lo, self._hi - self.episode_len + 1, size=n))

    # ------------------------------------------------------------------ internals

    def _insert(self, s: int, page: int, t: int) -> None:
        self._slot_page[s] = page
        self._page_slot[page] = s
        self._last_access[s] = t
        self._insert_time[s] = t
        self._hits[s] = 0
        self._total[s] = self._count.get(page, 0) + 1
        prev = self._last_seen.get(page)
        self._reuse_gap[s] = t - prev if prev is not None else t - self.start + 1
        self._slot_next[s] = self._next[t]

    def _evict(self, s: int) -> None:
        """Remove the page in slot s, remembering its history (a missed page is always inserted,
        so history only needs saving at eviction)."""
        page = int(self._slot_page[s])
        del self._page_slot[page]
        self._count[page] = int(self._total[s])
        self._last_seen[page] = int(self._last_access[s])

    def _advance(self) -> tuple[int, bool]:
        """Process requests until a miss with a full cache (returns missed=True, self.t at the miss)
        or the end of the window (missed=False). Returns (hits counted, missed)."""
        reqs, nxt, ps = self._reqs, self._next, self._page_slot
        la, hc, tot, sn = self._last_access, self._hits, self._total, self._slot_next
        C, t, end, h = self.cache_size, self.t, self._end, 0
        full = self._n_filled == C
        while t < end:
            p = reqs[t]
            s = ps.get(p)
            if s is not None:                    # hit
                la[s] = t
                hc[s] += 1
                tot[s] += 1
                sn[s] = nxt[t]
                if full:
                    h += 1
            elif not full:                       # cold fill: no decision, not counted
                self._insert(self._n_filled, p, t)
                self._n_filled += 1
                full = self._n_filled == C
            else:                                # miss with a full cache: decision needed
                self.t = t
                self._ep_hits += h
                self._ep_misses += 1
                return h, True
            t += 1
        self.t = t
        self._ep_hits += h
        return h, False

    def _step(self, slot: int) -> tuple[float, int, bool, int]:
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        slot = int(slot)
        if not 0 <= slot < self.cache_size:
            raise IndexError(f"slot {slot} out of range [0, {self.cache_size})")

        t0 = self.t
        self._evict(slot)
        self._insert(slot, self._reqs[t0], t0)
        self.t = t0 + 1
        self._ep_steps += 1

        hits, missed = self._advance()
        if missed:
            dt = self.t - t0
            return -(self.gamma ** dt), dt, False, hits
        self._done = True
        return 0.0, self._end - t0, True, hits


class VecCacheEnv:
    """N independent CacheEnvs stepped together, with auto-reset.

    obs: {"actor": [N, C, ACTOR_DIM], "priv": [N, C, PRIV_DIM]}
    rewards [N] float32, terminated [N] bool, truncated [N] bool, infos: list of N dicts.

    Auto-reset: when env i truncates, infos[i]["final_obs"] holds its last observation
    (use it to bootstrap), infos[i]["episode"] holds its stats, and obs[i] is already the
    first observation of a new episode.
    """

    def __init__(self, trace: Trace, cache_size: int, n_envs: int, seed: int = 0, **env_kwargs):
        """Env i is seeded with seed * 1000 + i, so runs with different seeds never share episodes."""
        self.envs = [CacheEnv(trace, cache_size, **env_kwargs) for _ in range(n_envs)]
        self.seed = seed
        self.n_envs = n_envs

    def reset(self) -> tuple[dict, list[dict]]:
        results = [env.reset(seed=self.seed * 1000 + i) for i, env in enumerate(self.envs)]
        return _stack([o for o, _ in results]), [info for _, info in results]

    def step(self, actions: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        obs, rewards, truncs, infos = [], np.zeros(self.n_envs, np.float32), np.zeros(self.n_envs, bool), []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, _, trunc, info = env.step(int(a))
            if trunc:
                info["final_obs"] = o
                o, _ = env.reset()           # rng keeps running, so the next start is new
            obs.append(o)
            rewards[i], truncs[i] = r, trunc
            infos.append(info)
        return _stack(obs), rewards, np.zeros(self.n_envs, bool), truncs, infos


def _stack(obs_list: list[dict]) -> dict:
    return {k: np.stack([o[k] for o in obs_list]) for k in ("actor", "priv")}
