# PPO Agent Design

The agent learns which cache slot to evict. It is PPO with an actor that sees only
the past and a critic that can be swapped by name (standard now, privileged later).
Simulator details: [`sim/DESIGN.md`](../sim/DESIGN.md). Project goals: [`DESIGN.md`](../DESIGN.md).

## 1. Files

| File | What it does |
|---|---|
| `agent/networks.py` | `SlotEncoder`, `Actor`, the `Critic` base class, `StandardCritic`, the `CRITICS` registry |
| `agent/ppo.py` | `RolloutBuffer`, `compute_advantages`, `PPOAgent` (act, collect, update, hooks) |
| `agent/config.py` | `load_config` / `validate_config` for `config.yaml` |
| `agent/metrics.py` | Person C: `explained_variance`, `gradient_variance` (imported by `train.py`) |
| `scripts/train.py` | One run = one (critic, cache size, seed); writes a CSV and a checkpoint to `--out-dir` (default `runs/`) |
| `scripts/bench_env.py` | Throughput benchmark: env steps/s, network cost, estimated training time per budget |
| `tests_agent/` | pytest checks, one file per task (`conftest.py` holds shared fixtures) |

```mermaid
flowchart LR
    TR["sim/traces.py<br/>trace_path, make_trace"] --> TRAIN["scripts/train.py"]
    CFG["config.yaml<br/>agent/config.py"] --> TRAIN
    TRAIN --> AG["agent/ppo.py<br/>PPOAgent"]
    NET["agent/networks.py<br/>Actor, CRITICS"] --> AG
    VE["sim/cache_env.py<br/>VecCacheEnv"] -- "obs, reward, discount" --> AG
    AG -- "slot" --> VE
    AG -- "as_policy()" --> POL["sim/policies.py<br/>evaluate"]
    AG -- "policy_gradient, buffer" --> MET["agent/metrics.py<br/>Person C"]
    MET --> TRAIN
    TRAIN --> RUNS[("runs/*.csv, *.pt")]

    classDef sim fill:#dbeafe,stroke:#2563eb,color:#000
    classDef agent fill:#dcfce7,stroke:#16a34a,color:#000
    classDef meas fill:#fef3c7,stroke:#d97706,color:#000
    class TR,VE,POL sim
    class TRAIN,CFG,AG,NET agent
    class MET,RUNS meas
```

The networks live in their own file so Person C's critic work never touches `ppo.py` or `train.py`.

## 2. Networks (`networks.py`)

**Slots are a set.** The env promises slot order means nothing, so every network runs the **same**
MLP on each slot, then pools over slots (mean and max). Reordering the slots reorders the actor's
logits the same way and leaves every value unchanged, and one network shape works for any C.

```mermaid
flowchart TB
    AO["actor_obs<br/>[B, C, ACTOR_DIM]"] --> ENC["SlotEncoder<br/>same MLP per slot"]
    ENC -- "slot_emb [B, C, h]<br/>+ pooled mean, max [B, 2h]" --> HEAD["head MLP per slot<br/>last layer gain 0.01"]
    HEAD --> LOG["logits [B, C]<br/>softmax over slots = eviction probs"]
    CI["critic input<br/>actor, or concat(actor, priv)"] --> CENC["SlotEncoder"]
    CENC -- "pooled [B, 2h]" --> VH["value head MLP"]
    VH --> VAL["value [B]"]

    classDef past fill:#dbeafe,stroke:#2563eb,color:#000
    classDef net fill:#f3f4f6,stroke:#6b7280,color:#000
    classDef out fill:#dcfce7,stroke:#16a34a,color:#000
    class AO,CI past
    class ENC,CENC,HEAD,VH net
    class LOG,VAL out
```

| Network | Sees `actor` (past) | Sees `priv` (future) | Output |
|---|---|---|---|
| `Actor` | yes | **never** (its `forward` takes only `actor_obs`) | logits `[B, C]` |
| `StandardCritic` | yes | no | value `[B]` |
| `PrivilegedCritic` (Person C) | yes | yes | value `[B]` |

**No shared trunk.** The actor and critic are separate networks with separate Adam optimizers.
A shared trunk (as in HW3's `ActorCritic`) would let `priv` leak into the actor through shared layers.

**Near-uniform start.** `mlp()` uses orthogonal init. The actor's last layer has gain 0.01 (value head: 1.0),
so the initial logits are almost equal and the first policy is close to uniform (entropy near `log C`).

**Split first head layer.** `Actor.forward` applies the head's first layer in two pieces: the
per-slot part on `slot_emb` and the pooled part, computed once per batch row and broadcast over slots.
This is mathematically identical to `head(concat(slot_emb_i, pooled))` and about 2.2x faster at C = 1024.

## 3. Critic interface and registry

| `Critic` contract | Rule |
|---|---|
| `uses_priv` | class attribute; if True the trainer passes `priv_obs`, else `None` |
| `__init__(hidden)` | only `hidden`, so every critic is built the same way and has the same width |
| `forward(actor_obs, priv_obs)` | returns value `[B]`; `priv_obs` is `None` when `uses_priv` is False |
| units | the output is in **scaled** return units (`return * (1 - gamma)`, about -0.5), or with `ppo.value_norm` in **normalized** units `z = (value - mean) / std`; `PPOAgent` converts back, so every value it stores or uses is in scaled units |
| `output_layer()` | the final `Linear(..., 1)`; default `self.head[-1]`. Value normalization rescales it |

`CRITICS` maps names to classes (`{"standard": StandardCritic}`); `make_critic(name, hidden)` builds
one and raises `ValueError` listing valid names. `PPOAgent` builds its critic this way, creates the
buffer with `store_priv=critic.uses_priv`, and routes inputs through `critic_inputs`.
Nothing else checks the critic's name.

### How to add the privileged critic

1. In `agent/networks.py`, write `PrivilegedCritic(Critic)` with `uses_priv = True`.
   Encode `concat(actor, priv)` per slot with `SlotEncoder(ACTOR_DIM + PRIV_DIM, hidden)`.
2. Keep the same `hidden` and head shape as `StandardCritic`, so the **only** difference is the input.
3. Register it: `CRITICS["privileged"] = PrivilegedCritic`.
4. Run `python -m pytest tests_agent -q`. The critic contract tests are parametrized over `CRITICS`,
   so the new critic gets shape and permutation checks for free.
5. Train: `python -m scripts.train --critic privileged --cache-size 64 --seed 0` (`--critic` choices = `sorted(CRITICS)`).

```python
class PrivilegedCritic(Critic):
    uses_priv = True

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        self.encoder = SlotEncoder(ACTOR_DIM + PRIV_DIM, hidden)
        self.head = mlp([2 * hidden, hidden, 1], out_gain=1.0)

    def forward(self, actor_obs, priv_obs=None):
        x = torch.cat([actor_obs, priv_obs], dim=-1)          # [B, C, ACTOR_DIM + PRIV_DIM]
        return self.head(self.encoder(x)[1]).squeeze(-1)      # pooled -> value [B]
CRITICS["privileged"] = PrivilegedCritic
```

## 4. One PPO iteration (`ppo.py`)

```mermaid
flowchart LR
    CR["collect_rollout<br/>T steps x N envs<br/>into agent.buffer"] --> CA["compute_advantages<br/>lam = 1, gamma^dt,<br/>bootstrap on trunc"]
    CA --> UP["update<br/>epochs x minibatches<br/>clipped PG + value MSE"]
    UP -- "next iteration" --> CR

    classDef step fill:#dcfce7,stroke:#16a34a,color:#000
    class CR,CA,UP step
```

```python
agent = PPOAgent(cache_size, "standard", cfg, device)
obs, infos = venv.reset()                             # VecCacheEnv(trace, C, n_envs, seed, episode_len=...)
obs, ep_stats = agent.collect_rollout(venv, obs)      # fills agent.buffer (T = rollout_decisions // n_envs)
stats = agent.update()                                # policy_loss, value_loss, entropy, kl, clipfrac
```

**Per-step discount.** Each step k uses the env's `discount_k = gamma ** dt_k` (`dt_k` = requests
until the next miss), not a fixed gamma. Pushing the next miss further away makes later costs count less.

**Truncation.** Episodes only end by truncation. A truncated step bootstraps with
`discount * V(info["final_obs"])` (stored as `next_value`), never V of the next episode's first obs,
and the advantage does not carry across the boundary.

**Reward scale.** Raw returns are about `-miss_rate / (1 - gamma)`, roughly -2000. Rewards are
multiplied by `reward_scale = 1 - gamma`, so returns and values sit near -0.5 at every cache size,
for both critics, which keeps the comparison fair.

**Advantages** (per env, backwards in time, `r_t` already scaled):

```
delta_t = r_t + discount_t * next_value_t - value_t
gae_t   = delta_t + discount_t * lam * (1 - trunc_t) * gae_{t+1}
ret_t   = gae_t + value_t
```

**Why `lam = 1`, and what it does not fix.** With `lam = 1` there is no bootstrapping inside a rollout:
`gae_t = G_t - V(s_t)`, where `G_t` is the discounted sum of rewards up to the rollout end. But each
`G_t` still ends in a bootstrap, `V` at the rollout end (or `V(final_obs)` at a truncation). With
32 envs x 256 steps a rollout covers about 500 requests per env, while the discount horizon is about
4096 requests, so `bootstrap_weight` is about 0.95: the targets are mostly the critic's own estimate.

| Role | Where | Bias |
|---|---|---|
| baseline | `- V(s_t)` in the advantage | none, for any critic, including the privileged one (the trace is exogenous and the actor never sees `priv`; Mao et al.) |
| bootstrap | `V` at the rollout end / truncation inside `G_t` | biased by critic error, for every critic |

So the privileged critic can help through both channels: lower baseline variance and better bootstrap
targets. The rollout shape (`n_envs` x steps per env, same 8192 decisions per update) sets the bootstrap
share. Report `bootstrap_weight` with the results.

### Arms: separating the two channels

Each run picks an **arm** (`--critic`, `agent.ppo.ARMS`) that says which critic does which job:

| Arm | Baseline (subtracted) | Bootstrap (inside the return) | Critics trained |
|---|---|---|---|
| `standard` | standard | standard | 1 |
| `privileged` | privileged | privileged | 1 |
| `mixed` | privileged | standard | 2 |
| `reverse` | standard | privileged | 2 |

```
R_t = GAE built with V_boot  + V_boot(s_t)     # only the bootstrap critic is in the return
A_t = R_t - V_base(s_t)                        # only the baseline critic is subtracted
```

In `mixed`, the future guess inside `R_t` is past-only, so a gain over `standard` comes from the
baseline alone (H1). `reverse` is the opposite split: the baseline is past-only, so a gain over
`standard` comes from the better bootstrap alone. Together the four arms form a 2×2:

- standard vs mixed: variance reduction only (H1)
- standard vs reverse: better bootstrap only
- standard vs privileged: total
- (mixed gain) + (reverse gain) vs (privileged gain): do the two effects add up, or interact?

Rules that keep the separation clean:

- In two-critic arms (`mixed`, `reverse`) both critics regress the **same** target `R_t`, built with
  the bootstrap critic. The baseline critic only ever enters through the subtraction.
- One shared `ValueNormalizer`; `preserve_outputs` rescales both critics' last layers.
- `agent.critic` is the baseline critic, `agent.boot_critic` the bootstrap critic (the same object for
  `standard` and `privileged`). `agent.value(obs)` is the bootstrap value (used for `next_value` and
  `final_obs`). The buffer stores both: `value` (baseline) and `boot_value` (bootstrap).
- Same actor, hyperparameters, rollout shape and critic architecture in every arm. Two-critic arms cost
  one extra critic forward/backward pass per minibatch.
- CSV: `value_loss` / `explained_var` are the baseline critic's; `value_loss_boot` /
  `explained_var_boot` are the bootstrap critic's (filled only for `mixed` and `reverse`). There both
  explained variances are on the same targets, so they directly show how much better the privileged critic predicts.
- `scripts.evaluate summary` prints speedup standard / privileged (total), standard / mixed
  (baseline only) and standard / reverse (bootstrap only) per cache size.

Run with `bash scripts/sweep.sh --critics "mixed reverse"` (all sizes) or add `--cache-sizes "64"` if
compute is tight. `mixed` is the priority: it tests H1 directly.

**Worked example** (1 env, 3 steps, illustrative numbers in scaled units). Step 1 truncates,
so its `next_value` is V(final_obs) and nothing after it affects steps 0 and 1.

| t | `r_t` | `discount_t` | `trunc_t` | `value_t` | `next_value_t` | `delta_t` | `gae_t` (advantage) | `ret_t` |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.20 | 0.9 | no | -0.60 | -0.50 (rollout end) | -0.05 | -0.05 | -0.65 |
| 1 | 0 | 0.8 | **yes** | -0.45 | -0.40 (final_obs) | 0.13 | 0.13 | -0.32 |
| 0 | -0.10 | 0.9 | no | -0.50 | -0.45 (= value_1) | -0.005 | -0.005 + 0.9 x 0.13 = 0.112 | -0.388 |

Check: `G_1 = 0 + 0.8 x (-0.40) = -0.32`, `G_0 = -0.10 + 0.9 x (-0.32) = -0.388`, and both advantages
equal `G - V`. A truncated step has reward 0 because the episode ended before another miss.

**Update.** `epochs` passes over shuffled minibatches of size `minibatch`. Actor loss: clipped
surrogate plus `entropy_coef * entropy / log(C)`, with advantages normalized per minibatch.
Critic loss: MSE(value, return), or with value normalization MSE(z, (return - mean) / std).

**Value normalization (`ppo.value_norm`, on by default).** Returns barely vary between states: on
C = 64 with a random policy they are about -0.607 with std 0.0076, because each return averages the
misses over about 4096 requests. Predicting them directly needs about 1% precision, and neither critic
managed it (explained variance stayed below 0 for whole runs). With value normalization:

- A `ValueNormalizer` keeps a running mean and std of the return targets: each `update()` moves them
  `value_norm_rate` (0.1) of the way toward this rollout's; the first rollout sets them.
- The critic predicts `z = (G - mean) / std` (about +-1). `act()` and `value()` return
  `mean + std * z`, so values, bootstraps, advantages and explained variance are all in scaled units as before.
- When the statistics change, `preserve_outputs` rescales the critic's last layer
  (`W <- W s_old / s_new`, `b <- (s_old b + m_old - m_new) / s_new`) so every real-unit value is unchanged (PopArt).
- The logged `value_loss` stays in scaled units (`z` loss times `std**2`), so it compares with older runs.
- Checkpoints store the statistics; loading one with the other `value_norm` setting raises. Configs or
  checkpoints without the key mean "off".

It changes only the critic's internal units: the rewards, the actor's update and the fairness of the
comparison (both critics get it) are unchanged.

- **Clip only.** KL and clipfrac are logged but never stop an epoch early, so both critics get
  exactly the same number of gradient steps.
- **Entropy / log C** lies in [0, 1] at every C, so one `entropy_coef` means the same exploration pressure.
- **Two optimizers** (`actor_lr`, `critic_lr`), each with grad-norm clipping at `max_grad_norm`, so no `vf_coef`.
  Strictly on-policy: the buffer holds one rollout and is overwritten each iteration.

## 5. Hooks for metrics and evaluation

| Hook | Use |
|---|---|
| `agent.buffer.sample(size)` | random batch dict (no replacement) from the current rollout |
| `agent.policy_gradient(batch)` | flat gradient of `-(advantage * logp).mean()` w.r.t. actor params; changes no weights, no critic |
| `agent.as_policy()` | greedy `policy(env) -> slot` (argmax logits on `env.observe()["actor"]`) |
| `agent.critic_inputs(batch)` | `(actor_obs, priv_obs or None)`: the only place that decides if the critic sees `priv` |
| `agent.buffer.value`, `agent.buffer.ret` | after `update()`: this rollout's values and returns `[T, N]` |

```python
g = [agent.policy_gradient(agent.buffer.sample(2048)) for _ in range(16)]   # gradient variance (H1)
ev = explained_variance(agent.buffer.value, agent.buffer.ret)               # does the critic help?
miss = sim.policies.evaluate(trace, C, agent.as_policy(), n_episodes=8)      # same windows as baselines
```

Metrics in `agent/metrics.py` (imported by `train.py`; its local fallbacks only run if the import fails):

| Function | Returns | Notes |
|---|---|---|
| `explained_variance(values, returns)` | `1 - Var(G - V) / Var(G)` over all elements | 1 = perfect, 0 = no better than the mean return, < 0 = worse than the mean; nan if `Var(G) = 0`. A constant offset in V does not count, so it measures per-state accuracy only |
| `gradient_variance(agent, n_batches=16, batch_size=2048)` | trace of the policy-gradient covariance over `n_batches` random minibatches | raw advantages, so it scales with advantage size squared and depends on the current policy: compare runs at the same update index and `batch_size`; needs `n_batches >= 2` |

**Batch dict keys** (from `RolloutBuffer.minibatches` / `sample`, flattened over `[T, N]`):

| Key | Shape | Meaning |
|---|---|---|
| `actor`, `priv` | `[B, C, ACTOR_DIM]`, `[B, C, PRIV_DIM]` | past features; future features (only if the buffer stores `priv`) |
| `action` | `[B]` int64 | evicted slot |
| `logp` | `[B]` | log-prob of the action under the rollout policy |
| `value` | `[B]` | critic value at collection time (scaled) |
| `advantage` | `[B]` | `ret - value` |
| `return` | `[B]` | critic regression target |

**CSV** `{out_dir}/{critic}_c{C}_s{seed}.csv`, one row per update (flushed as it goes); a blank cell
means the metric was not computed that update. Columns, in order (`scripts/train.py` `COLUMNS`):

| Column | Meaning |
|---|---|
| `update`, `decisions`, `requests` | update index (from 1); cumulative eviction decisions; cumulative trace requests (sum of `dt`) |
| `wall_time` | seconds since training started |
| `policy_loss`, `value_loss`, `entropy`, `kl`, `clipfrac` | `update()` averages over minibatches; `entropy` is divided by `log C` |
| `explained_var` | `explained_variance(buffer.value, buffer.ret)`, every update |
| `bootstrap_weight` | mean fraction of each return target's discount mass that comes from the critic's bootstrap: `w_t = discount_t * (1 if trunc_t or t == T-1 else w_{t+1})` |
| `rollout_miss_ratio` | decisions / requests in this rollout (every decision is a miss): miss ratio of the stochastic training policy, every update |
| `train_miss_ratio` | mean `info["episode"]["miss_ratio"]`, only when a 20k-request episode ended this rollout (often blank) |
| `eval_miss_ratio` | greedy `as_policy()` on the fixed eval windows, every `eval_every` updates and at the last update |
| `grad_var` | `gradient_variance(...)`, every `gradvar_every` updates |

**Checkpoint** `{out_dir}/{critic}_c{C}_s{seed}.pt`: `{"agent": agent.state_dict(), "cfg", "update",
"seed", "decisions"}`. It holds a config dict, so load it with `torch.load(path, weights_only=False)`,
then `PPOAgent(C, critic, ckpt["cfg"]).load_state_dict(ckpt["agent"])`.

## 6. Config knobs (`config.yaml`)

Cache size, critic, and seed come from the command line; everything else is here.

| Key | Meaning |
|---|---|
| `trace_len`, `episode_len` | requests per generated trace (stored at `trace_path(C)`); requests per episode |
| `n_envs` | parallel envs in `VecCacheEnv` |
| `total_decisions[C]` | training budget (eviction decisions) per cache size; provisional until the benchmark |
| `model.hidden` | width of every MLP layer; actor and critics are the same size |
| `ppo.rollout_decisions` | decisions per update across all envs (must be a multiple of `n_envs`; 32 x 256) |
| `ppo.epochs`, `ppo.minibatch` | passes over each rollout; samples per gradient step |
| `ppo.clip`, `ppo.lam` | PPO ratio clip; GAE lambda (1 = no bootstrap inside a rollout; see "Why `lam = 1`") |
| `ppo.actor_lr`, `ppo.critic_lr` | Adam learning rates of the two optimizers |
| `ppo.value_norm`, `ppo.value_norm_rate` | critic predicts normalized returns (see "Value normalization"); weight of each rollout in the running mean / std |
| `ppo.entropy_coef` | multiplies `entropy / log(C)` |
| `ppo.max_grad_norm` | grad-norm clip, applied to each network |
| `log.eval_every`, `log.eval_episodes` | updates between evaluations; eval windows per evaluation |
| `log.gradvar_every` | updates between gradient-variance measurements |
| `log.gradvar_batches`, `log.gradvar_batch_size` | number and size of batches for gradient variance |
| `log.checkpoint_every` | updates between checkpoints |

## 7. Running

```bash
# from the repo root
python -m pytest -q                    # sim tests.py + tests_agent/
python -m pytest -q -m "not slow"      # skip the slow learning check
python -m scripts.train --critic standard --cache-size 64 --seed 0 \
    [--device {auto,cpu,mps,cuda}] [--total-decisions N] [--config config.yaml] [--out-dir runs]
python -m scripts.bench_env            # throughput: env, networks, estimated time per budget
```

- **Device:** `auto` uses cuda if available, otherwise cpu. MPS is opt-in (`--device mps`; see below).
- **Outputs:** CSV and checkpoint (every `checkpoint_every` updates and at the end) in `--out-dir`.
  A missing trace `data/trace_c{C}_s0.npz` is generated and saved.

### Known behavior

- **Greedy eval is volatile early.** `as_policy()` takes the argmax of a near-uniform policy, so small
  logit changes flip many choices (C = 8 runs swung 0.45 to 0.89 between consecutive evals).
  Use `rollout_miss_ratio` for early trends.
- **`gamma = 1 - 1/4096` learns slowly.** With the current rollout shape, early updates are small and
  noisy (KL about 1e-4 to 1e-3; entropy stays above 0.85 of `log C` after 60 updates at C = 8).
  With `gamma = 1 - 1/64` the same code reliably beats LRU (4/4 seeds reach greedy 0.46 to 0.48 vs
  LRU 0.60, ARC about 0.45, with the actor features divided by `log1p(4C)`, both with and without
  value normalization; before the rescaling, 0.46 to 0.50), which is what the slow test checks.
- **MPS crashes** on torch 2.15 / macOS 14.6. On the M4 use `--device cpu`; run C = 1024 on the cluster (cuda).
- **Throughput** (`scripts/bench_env.py`, M4 CPU, before the split head layer): the network update
  dominates; C = 1024 took about 66 s per 8192-decision update (actor head now ~2.2x faster); env <= 7%.

## 8. Tests (`tests_agent/`)

Run with `python -m pytest tests_agent -q`. Main checks:

- [x] `config.yaml` has every required key, a budget for C = 64, 256, 1024, and `rollout_decisions % n_envs == 0`
- [x] `validate_config` rejects a missing key; stub signatures match the contracts
- [x] every `CRITICS` entry subclasses `Critic`; `make_critic("nope")` raises
- [x] shapes at C = 8, 64, 1024; permuting slots permutes logits and leaves every critic's value unchanged
- [x] `priv` cannot change the actor's output (closes the box in `sim/DESIGN.md`); critics with `uses_priv = False` ignore it
- [x] initial actor entropy near `log C`; `update` changes both networks and lowers value loss on a fixed buffer
- [x] `lam = 1` advantages equal the direct discounted sum; truncation stops accumulation; `lam = 0` gives the TD error
- [x] `store_priv` allocation; `minibatches` covers every index once; `sample(n)` returns n rows; reward scale applied
- [x] `act` log-probs match the actor; `next_value == V(final_obs)` on truncated steps; first minibatch has ratio 1
- [x] `policy_gradient` changes no weights; `as_policy` works with `evaluate`; `state_dict` round-trips
- [x] a privileged critic plugs in by registration alone (`PrivProbeCritic`): `priv` is stored, routed, and trained on
- [x] value normalization: statistics set by the first rollout then a moving average; `preserve_outputs` leaves every
  real-unit value unchanged (both critics); a ±0.006 target is fit with explained variance > 0.8 normalized vs < 0.3 direct;
  logged value loss in real units; checkpoints round-trip, a value_norm mismatch raises, old checkpoints load
- [x] (slow) at C = 8 with `gamma = 1 - 1/64`, rollout miss ratio falls and the greedy policy beats LRU
- [x] `train.py`: CSV has exactly `COLUMNS`, checkpoint loads; same seed, same rows; unknown `--critic` rejected
- [x] `train.py`: missing trace is generated; `bootstrap_weight` on a hand-built buffer; local metric fallbacks
- [x] arms (`test_arms.py`): roles per arm; the return ignores the baseline critic and `advantage = return - value`
  (any lam); one critic gives plain GAE; for `mixed` and `reverse`: rollout values come from the right critic and
  `next_value` from the bootstrap critic; scrambling the baseline critic leaves returns unchanged; `update` trains
  both critics; shared value normalization preserves both; checkpoints round-trip; `train.py` fills the `_boot`
  columns only for two-critic arms
- [x] `metrics.py`: explained variance is 1 / 0 / < 0 / nan at its reference points and ignores shape and a constant
  offset; gradient variance is finite, changes no weights, grows exactly 4x when advantages double, and is 0 for zero
  advantages; `train.py` imports these, not its fallbacks
