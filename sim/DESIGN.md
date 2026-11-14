# Cache Simulator Design

The simulator replays a list of page requests through a cache with C slots.
The agent is asked to act **only when a request misses and the cache is full**.

## Files

| File | What it does |
|---|---|
| `traces.py` | Makes request traces and computes `next_use` |
| `cache_env.py` | The cache + RL environment |
| `policies.py` | Baselines: Random, LRU, LFU, ARC, Belady |

```mermaid
flowchart LR
    T["traces.py<br/>reqs + next_use"] --> E["cache_env.py<br/>CacheEnv"]
    E -- "obs, reward" --> AG["PPO agent<br/>(agent/)"]
    AG -- "slot" --> E
    E --> P["policies.py<br/>baselines"]
    P -- "slot" --> E

    classDef sim fill:#dbeafe,stroke:#2563eb,color:#000
    classDef ext fill:#f3f4f6,stroke:#6b7280,color:#000
    class T,E,P sim
    class AG ext
```

The agent and the baselines drive the **same** env, so they are measured identically.

## 1. Traces (`traces.py`)

A trace is an array of page IDs, e.g. `[5, 2, 5, 9, 2, ...]`.

**Generator:** three streams **interleaved**, like several clients sharing one
cache. Each request comes from one stream, picked at random:

| Stream | Share | What it does | Why |
|---|---|---|---|
| Hot set (Zipf) | 60% | C popular pages; the set changes every 100C requests | worth keeping; old popularity goes stale |
| Scans | 25% | sequential pages, mostly used once | junk that pushes hot pages out of LRU |
| Loops | 15% | 0.5C to 2C pages repeated 2 to 5 times | recency alone fails when loop > C |

**Why interleaved:** we need room for a **past-only** policy to beat LRU
(Belady sees the future, our actor doesn't). With interleaving, ARC, which is
past-only, clearly beats LRU. When the patterns ran one after another, ARC
barely beat LRU, so there was little an agent could learn.

**This does not bias the experiment.** We compare the standard critic against
the privileged critic, and both train on the same traces. Baselines are only
reference points. To stay honest:

- The generator was chosen from baseline numbers only, before any training. It is now frozen.
- Report "gap closed"; don't claim "beats LRU".
- If time allows, check results on a real trace.

**`next_use[t]`** = when page `reqs[t]` is requested next (or `N` = never).
Computed in one pass. This is the **only** future information.

**Split:** first 80% of the trace = train, last 20% = eval.

```python
trace = make_trace(n, cache_size, seed)          # Trace(reqs, next_use, cache_size, seed)
save_trace(trace_path(cache_size), trace);  trace = load_trace(trace_path(cache_size))
```

## 2. Environment (`cache_env.py`)

### What a step is

```mermaid
flowchart TB
    R["Next request"] --> Q1{"In cache?"}
    Q1 -- "yes" --> H["Hit<br/>update page stats"]
    Q1 -- "no" --> Q2{"Cache full?"}
    Q2 -- "no" --> I["Insert into<br/>free slot"]
    Q2 -- "yes" --> S["STEP<br/>agent picks a slot to evict"]
    S --> X["Evict + insert<br/>return obs, reward, dt"]
    H --> R
    I --> R
    X --> R

    classDef step fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#000
    class S step
```

Example with 3 slots:

```
request:  A     B     C     A     D      B     E
          fill  fill  fill  hit   STEP   hit   STEP
```

### API

Full signatures and docstrings: `cache_env.py`, `traces.py`, `policies.py`.

```python
env = CacheEnv(trace, cache_size, episode_len=20_000, split="train")
obs, info = env.reset(seed=0)             # random start, fill cache, go to first step
obs, reward, terminated, truncated, info = env.step(slot)

venv = VecCacheEnv(trace, cache_size, n_envs=16, seed=0)   # batched + auto-reset, for PPO
```

**Promises to the agent/metrics code:**

1. Every step has a full cache: obs is always `[C, F]`, every slot is a legal action, no masks.
2. Slot order means nothing: treat slots as a set.
3. obs always has both `actor` and `priv`; training code decides who sees `priv`.
4. Episodes only end by running out of requests: `truncated=True`, never `terminated`.
   Bootstrap from the final obs (in `VecCacheEnv`: `info["final_obs"]`).
5. Feature sizes come from `ACTOR_DIM` / `PRIV_DIM`; never hard-code them.

### State (one entry per slot)

| Array | Meaning |
|---|---|
| `slot_page` | page in the slot (+ dict `page -> slot`) |
| `last_access` | time of last request |
| `insert_time` | time inserted |
| `hits` | hits since inserted |
| `total_requests` | requests to the page this episode (kept across evictions) |
| `reuse_gap` | gap before the request that inserted the page |
| `slot_next` | next-use time (**critic/Belady only**) |

### Observations

`obs = {"actor": [C, 5], "priv": [C, 3]}`

```mermaid
flowchart LR
    PAST["obs['actor']<br/>PAST"] --> ACT["Actor"]
    PAST --> SC["Standard critic"]
    PAST --> PC["Privileged critic"]
    FUT["obs['priv']<br/>FUTURE"] --> PC

    classDef past fill:#dbeafe,stroke:#2563eb,color:#000
    classDef fut fill:#fee2e2,stroke:#dc2626,color:#000
    class PAST past
    class FUT fut
```

**Actor features** (`obs["actor"]`, past only). Seen by the actor and both critics.

| Feature | Value | What it means | Why it helps |
|---|---|---|---|
| recency | `log1p(t - last_access)` | How long since the page was last used | Recently used pages are often used again (what LRU uses) |
| age | `log1p(t - insert_time)` | How long the page has been in the cache | An old page with no hits is probably junk |
| frequency | `log1p(hits)` | Hits since the page was inserted (resets on eviction) | Pages hit while cached are worth keeping |
| total requests | `log1p(total_requests)` | Requests to the page this episode, even across evictions | Separates popular pages (high count) from scan pages (count 1) |
| reuse gap | `log1p(reuse_gap)` | When it was inserted, how long since its previous request | Pages that came back fast tend to come back fast again (hot pages small, loop pages about loop size, new pages large) |

`log1p` keeps large time values on a small, smooth scale. The last two features
give the actor the history ARC uses, so ARC's gain over LRU is learnable.

**Privileged features** (`obs["priv"]`, future). Seen by the **privileged critic only**.
`d = slot_next - t` is how many requests until the page is needed again; `H = 4C` is the horizon.

| Feature | Value | What it means | Why it helps the critic |
|---|---|---|---|
| distance | `log1p(min(d, H)) / log1p(H)` | How soon the page is needed, from 0 (now) to 1 (beyond H) | Pages needed soon will cause misses if evicted |
| dead | `1 if d > H else 0` | The page will not be needed within the horizon | Dead pages are free to evict; many dead pages mean few future misses |
| Belady rank | rank of `d` / (C-1) | Order of next use among cached pages; 1 = used last | 1 marks the page Belady would evict, i.e. the best choice |

With these, the critic can estimate how many misses are coming, so its value
estimate is more accurate and the advantage `G - V(s)` is less noisy.

**Who sees what:**

| | Actor features | Privileged features |
|---|---|---|
| Actor | yes | **never** (it is deployed, so it can't see the future) |
| Standard critic | yes | no |
| Privileged critic | yes | yes (only used in training, then thrown away) |

### Reward

Each miss costs -1, **discounted by time (requests), not by steps**.

```
time (requests) ─────────────────────────────────────────▶
      step k                                  next miss
        │◀──────────────── dt ─────────────────▶│

reward   = -gamma ** dt     a later miss costs less
discount =  gamma ** dt     PPO multiplies the next value by this
gamma    =  1 - 1/4096      same for every cache size
```

`info = {"dt": ..., "discount": ..., "hits": ...}`. If the episode ends before
another miss: `reward = 0`, `truncated = True`.

Why: with a full cache every miss is a step, so a plain "-1 per step" is
the same for every action and the agent learns nothing. Time-based
discounting rewards pushing the next miss further away.

### Episodes

```
trace:   [========== train 80% ==========][=== eval 20% ===]
episode:        |fill|-- steps ------------|
                start  (not counted)       start + episode_len  -> truncated
```

- Start at a random point in the split (or a fixed `start` for evaluation), run `episode_len` requests.
- Misses while filling the empty cache are **not counted**.
- The last step returns `truncated=True` and `info["episode"]` with the miss ratio.

## 3. Baselines (`policies.py`)

Each is a function `policy(env) -> slot` (ARC is a class that also has `reset(env)`):

| Policy | Evicts | Role |
|---|---|---|
| Random | random slot | sanity floor |
| LRU | smallest `last_access` | simple past-only reference |
| LFU | fewest `total_requests` (ties: LRU) | simple past-only reference |
| ARC | adapts between recency and frequency | **strong past-only reference**: how much a past-only agent can gain |
| Belady | largest `slot_next` | optimal, sees the future: upper bound |

```
miss ratio:  Random ≥ LRU  >  [ target ]  >  ARC  >  Belady
                         └─ room a past-only agent can reach ─┘
```

**Target miss ratio** = midpoint between LRU and ARC (`target_miss_ratio`).
ARC shows it is reachable without seeing the future.

Baselines on 2M-request traces (eval split):

| C | LRU | ARC | Belady | Target |
|---|---|---|---|---|
| 64 | 0.555 | 0.435 | 0.381 | 0.495 |
| 256 | 0.536 | 0.437 | 0.378 | 0.487 |
| 1024 | 0.520 | 0.471 | 0.404 | 0.495 |

`run_episode(env, policy)` runs a baseline through the same env and returns episode stats.
`evaluate(trace, C, policy)` gives the mean miss ratio on the fixed eval windows.

## 4. Tests (`tests.py`)

Run with `python tests.py`. Main checks:

- [x] Belady <= every baseline; matches brute force on tiny traces
- [x] LRU matches a simple `OrderedDict` version
- [x] ARC stays in sync with the cache, and resists scans
- [x] ARC clearly beats LRU at C = 64, 256, 1024 (past-only room to learn)
- [x] history features match a direct count over the trace
- [x] same past with a different future gives identical actor obs
- [x] rewards differ between actions (no constant -1)
- [ ] changing `priv` does not change the actor's output (needs the networks, goes with `ppo.py`)

## Knobs to tune

`episode_len`, `H`, `gamma`, generator mix, feature columns.
If too slow: add numba to the hit-processing loop only.
