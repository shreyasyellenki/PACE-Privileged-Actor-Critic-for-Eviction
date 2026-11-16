# PACE: Project Design

**Question:** does a PPO critic that sees each cached page's next-use time
(Belady's information) make learning cache eviction faster?

- **H1:** lower policy-gradient variance
- **H2:** fewer steps to a target miss ratio
- **H3:** the speedup grows with cache size (longer reward delay)

The actor never sees the future, so the learned policy is still deployable.
Simulator details: [`sim/DESIGN.md`](sim/DESIGN.md). Agent details: [`agent/DESIGN.md`](agent/DESIGN.md).

---

## 1. Big picture

How the pieces connect, grouped by owner.

```mermaid
flowchart TB
    subgraph SIM["sim/ · Person A"]
        T["Trace<br/>requests + next_use"]
        E["CacheEnv<br/>the simulator"]
        B["Baselines<br/>LRU · LFU · ARC · Random · Belady"]
    end
    subgraph AGENT["agent/ppo.py + train.py · Person B"]
        P["PPO<br/>actor + critic"]
    end
    subgraph MEAS["metrics + scripts · Person C"]
        M["Metrics<br/>gradient variance<br/>explained variance"]
        V["Evaluate<br/>miss ratio vs target"]
        F["Plots"]
    end

    T --> E
    T --> B
    E -- "obs, reward" --> P
    P -- "slot to evict" --> E
    P -- "training stats" --> M
    P -- "checkpoints" --> V
    B -- "baseline miss ratios" --> V
    M --> F
    V --> F

    classDef sim fill:#dbeafe,stroke:#2563eb,color:#000
    classDef agent fill:#dcfce7,stroke:#16a34a,color:#000
    classDef meas fill:#fef3c7,stroke:#d97706,color:#000
    class T,E,B sim
    class P agent
    class M,V,F meas
```

---

## 2. What a step is

The agent acts **only on a miss when the cache is full**. Everything else
is handled by the simulator.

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

---

## 3. Who sees what

The env always returns both parts. The training code decides who gets `priv`.

```mermaid
flowchart LR
    PAST["obs['actor']<br/>PAST<br/>recency · age · frequency<br/>total requests · reuse gap"]
    FUT["obs['priv']<br/>FUTURE<br/>next-use distance · dead · Belady rank"]

    ACT["Actor<br/>picks the slot<br/>(deployed)"]
    SC["Standard critic<br/>V(s)"]
    PC["Privileged critic<br/>V(s, future)"]

    PAST --> ACT
    PAST --> SC
    PAST --> PC
    FUT --> PC

    classDef past fill:#dbeafe,stroke:#2563eb,color:#000
    classDef fut fill:#fee2e2,stroke:#dc2626,color:#000
    classDef net fill:#f3f4f6,stroke:#6b7280,color:#000
    class PAST past
    class FUT fut
    class ACT,SC,PC net
```

| | Actor | Standard critic | Privileged critic |
|---|---|---|---|
| Sees past (`actor`) | yes | yes | yes |
| Sees future (`priv`) | **never** | no | yes |
| Output | probability per slot | V(s) | V(s, future) |
| Kept after training | yes | no | no |

Both critics have the same size. The **only** difference is the input.

### Actor features (`obs["actor"]`, past only)

Seen by the actor and both critics. Each value below is divided by `log1p(4C)`.

| Feature | Value (÷ `log1p(4C)`) | What it means | Why it helps |
|---|---|---|---|
| recency | `log1p(t - last_access)` | How long since the page was last used | Recently used pages are often used again (what LRU uses) |
| age | `log1p(t - insert_time)` | How long the page has been in the cache | An old page with no hits is probably junk |
| frequency | `log1p(hits)` | Hits since the page was inserted (resets on eviction) | Pages hit while cached are worth keeping |
| total requests | `log1p(total_requests)` | Requests to the page this episode, even across evictions | Separates popular pages (high count) from scan pages (count 1) |
| reuse gap | `log1p(reuse_gap)` | When it was inserted, how long since its previous request | Pages that came back fast tend to come back fast again (hot pages small, loop pages about loop size, new pages large) |

`log1p` keeps large time values on a small, smooth scale. The last two features
give the actor the history ARC uses, so ARC's gain over LRU is learnable.

**Why divide by `log1p(4C)`.** Raw `log1p` values sit around 4 to 7 (std about 1.2), while the
`priv` features are in [0, 1]. With past features that much larger, the privileged critic was slow
to learn to use `priv`. Dividing by `log1p(4C)`, the same reference the `priv` distance uses, puts
both on a similar scale: 1.0 means "4C requests ago" for past features and "4C requests from now"
for the next-use distance. Values are usually in [0, 1.6]; they are not clipped, so nothing is lost.
This is a fixed rescaling, not mean-0 / std-1 normalization (`frequency`, for example, stays small
because most cached pages have no hits). The divisor depends only on C, never on the `priv` horizon
or the episode length, so the actor always sees the same scale in training and evaluation.

| C = 64 (random policy) | recency mean / std | reuse gap mean / std | `priv` std |
|---|---|---|---|
| raw `log1p` | 3.88 / 1.22 | 6.24 / 1.54 | 0.19 to 0.46 |
| ÷ `log1p(4C)` | 0.70 / 0.22 | 1.13 / 0.28 | (unchanged) |

### Privileged features (`obs["priv"]`, future)

Seen by the **privileged critic only**. `d = slot_next - t` is how many requests
until the page is needed again; `H = 4C` is the horizon.

| Feature | Value | What it means | Why it helps the critic |
|---|---|---|---|
| distance | `log1p(min(d, H)) / log1p(H)` | How soon the page is needed, from 0 (now) to 1 (beyond H) | Pages needed soon will cause misses if evicted |
| dead | `1 if d > H else 0` | The page will not be needed within the horizon | Dead pages are free to evict; many dead pages mean few future misses |
| Belady rank | rank of `d` / (C-1) | Order of next use among cached pages; 1 = used last | 1 marks the page Belady would evict, i.e. the best choice |

With these, the critic can estimate how many misses are coming, so its value
estimate is more accurate and the advantage `G - V(s)` is less noisy.

---

## 4. Reward and discounting

Every miss costs -1, discounted by **time in requests**, not by steps.

```
time (requests) ─────────────────────────────────────────▶
      step k                                  next miss
        │◀──────────────── dt ─────────────────▶│

reward   = -gamma ** dt     a later miss costs less
discount =  gamma ** dt     multiply the next value by this
gamma    =  1 - 1/4096      same for every cache size
```

| Next miss after | Reward |
|---|---|
| 5 requests | -0.999 (bad eviction) |
| 2000 requests | -0.61 (good eviction) |

Why: with a full cache every miss is a step, so plain "-1 per step" is the
same for every action and the agent learns nothing.

---

## 5. Training loop

One PPO iteration. Repeat until the step budget is used.

```mermaid
flowchart TB
    S1["1 · Collect rollout<br/>32 envs × 256 steps<br/>store obs, slot, reward, discount"]
    S2["2 · Critic scores each state<br/>V(s)"]
    S3["3 · Advantages<br/>A = G − V(s)<br/>G uses discount = γ^dt"]
    S4["4 · Update<br/>actor: clipped policy gradient<br/>critic: fit V(s) to G"]
    S1 --> S2 --> S3 --> S4
    S4 -- "next iteration" --> S1
```

Rules for `ppo.py`:

- Use `discount` from the env, not a fixed gamma.
- Value normalization: returns barely vary between states (about -0.607 ± 0.008), so both critics predict
  `(G - mean) / std` and PPO converts back to real units; see [`agent/DESIGN.md`](agent/DESIGN.md).
- Episodes are **truncated**: bootstrap with `discount * V(final_obs)`.
- Main runs use lambda = 1 (no bootstrapping inside a rollout), but targets still bootstrap from V at the
  rollout end, so the critic is also a bootstrap target, not only a baseline; see [`agent/DESIGN.md`](agent/DESIGN.md).
- The two jobs can be given to different critics with the `mixed` and `reverse` arms (section 7).

---

## 6. Measurement

What is measured during training, and where it goes.

```mermaid
flowchart TB
    TR["Training run"]
    TR -- "every update" --> XV["Explained variance<br/>1 − Var(G − V) / Var(G)"]
    TR -- "every 25 updates" --> GV["Gradient variance<br/>freeze, 16 batches"]
    TR -- "every 10 updates" --> EV["Evaluate actor<br/>fixed eval windows"]
    BL["LRU + ARC<br/>same eval windows"] --> TG["Target miss ratio<br/>midpoint of LRU and ARC"]
    EV --> ST["Steps to target"]
    TG --> ST
    XV --> CSV[("runs/critic_cC_sSEED.csv")]
    GV --> CSV
    EV --> CSV
    ST --> CSV
```

| Metric | Answers |
|---|---|
| Gradient variance | H1 |
| Steps to target (speedup = standard / privileged) | H2 |
| Speedup vs cache size | H3 |
| Explained variance | Does the critic use `priv`? |
| Miss ratio, gap closed vs LRU and Belady | Overall quality |

`scripts/evaluate.py` computes these, using the same eval windows and settings as the in-training eval:

```bash
python -m scripts.evaluate baselines                     # runs/baselines.csv: LRU, LFU, ARC, Random, Belady per C
python -m scripts.evaluate checkpoint runs/*.pt          # greedy miss ratio of saved actors
python -m scripts.evaluate summary --runs-dir runs       # runs/summary.csv + per-C table and speedup
```

| Summary value | Definition |
|---|---|
| steps to target | decisions until the run **reaches the target and stays there**: the first eval after which the mean of the last 3 evals is <= target at every later eval (`--rule first` counts the first time instead; `--smooth` sets the 3) |
| speedup | mean steps to target, standard / privileged, per C; a run that never reaches the target counts as its full budget, so the speedup is then only a bound. With `mixed` / `reverse` runs, also standard / mixed (baseline only) and standard / reverse (bootstrap only) |
| gap closed | `(LRU - m) / (LRU - Belady)`, with `m` the mean of the last 3 evals: 0 = LRU, 1 = Belady |
| AUC | mean eval miss ratio over all evals (area under the learning curve; lower = learned faster) |

**Why "stays".** Greedy evals are noisy early, and a run can dip below the target and then get worse:
one C = 64 run was below target for three evals around update 30, then stayed near 0.56 (worse than
LRU) for the rest of training. Counting the first crossing would credit it with reaching the target.

**Why the target uses ARC, not Belady:** Belady sees the future, so a target near it may be
unreachable for our past-only actor. ARC is past-only and clearly beats LRU on our traces,
so the LRU–ARC midpoint is a target a past-only agent can reach. If neither critic reaches it,
H1 (gradient variance) still has an answer, and learning speed can be compared by area
under the learning curve.

---

## 7. Experiments

**18 runs** = 2 critics × 3 cache sizes (64, 256, 1024) × 3 seeds.

```mermaid
flowchart LR
    G["1 · Generate traces<br/>one per cache size"] --> BL["2 · Run baselines<br/>fix the target"]
    BL --> SW["3 · sweep.sh<br/>18 training runs"]
    SW --> PL["4 · plot.py<br/>figures"]
```

Figures: learning curves per cache size, gradient variance over training, speedup vs cache size.

### Extra arms: `mixed` and `reverse` (separate the two ways the privileged critic can help)

PPO fills in most of each return target with the critic's guess of the future (the bootstrap,
`bootstrap_weight` ≈ 0.9). So the privileged critic can help in two ways: as a better **baseline**
(less gradient noise, our hypothesis H1) and as a better **bootstrap** (a better guess inside the target).
The extra arms give each job to a different critic, completing a 2×2:

| | Standard bootstrap | Privileged bootstrap |
|---|---|---|
| **Standard baseline** | `standard` | `reverse` |
| **Privileged baseline** | `mixed` | `privileged` |

| Comparison | Shows |
|---|---|
| standard vs mixed | the gain from the baseline alone (H1) |
| standard vs reverse | the gain from the bootstrap alone |
| standard vs privileged | the total gain (main result) |
| (mixed gain) + (reverse gain) vs (privileged gain) | whether the two effects simply add up, or interact |

`mixed` matters most because it tests H1 directly. Run with `bash scripts/sweep.sh --critics "mixed reverse"`
(18 runs), or add `--cache-sizes "64"` (6 runs) if compute is tight.
Details: [`agent/DESIGN.md`](agent/DESIGN.md#arms-separating-the-two-channels).

---

## 8. Interfaces between teammates

Agree on these first, then everyone works in parallel against fakes.

```mermaid
flowchart LR
    A["Person A<br/>sim/"]
    B["Person B<br/>ppo.py · train.py"]
    C["Person C<br/>metrics · eval · plots"]
    A -- "env API" --> B
    A -- "eval windows + baselines" --> C
    B -- "CSV logs + checkpoints" --> C

    classDef a fill:#dbeafe,stroke:#2563eb,color:#000
    classDef b fill:#dcfce7,stroke:#16a34a,color:#000
    classDef c fill:#fef3c7,stroke:#d97706,color:#000
    class A a
    class B b
    class C c
```

| From → To | Contract |
|---|---|
| A → B | `reset() -> obs, info` · `step(slot) -> obs, reward, terminated, truncated, info` · `ACTOR_DIM`, `PRIV_DIM` |
| A → C | `eval_starts(n)` · `info["episode"]["miss_ratio"]` · `evaluate(trace, C, policy)` |
| B → C | one CSV per run · checkpoints in `runs/*.pt` |

---

## 9. Repo layout

```
sim/        traces.py, cache_env.py, policies.py, DESIGN.md
agent/      networks.py, ppo.py, config.py, metrics.py, DESIGN.md
scripts/    train.py, evaluate.py, plot.py, sweep.sh, bench_env.py
tests.py    correctness checks (sim)
tests_agent/ agent and train.py checks
pytest.ini  pytest settings (slow marker)
config.yaml shared settings
data/       traces (gitignored)
runs/       logs, checkpoints (gitignored)
```

Run from the repo root: `python -m scripts.train --critic privileged --cache-size 64 --seed 0`
