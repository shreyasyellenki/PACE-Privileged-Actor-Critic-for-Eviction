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
| `agent/metrics.py` | Person C: `explained_variance`, `gradient_variance` <!-- verify in T6b --> |
| `scripts/train.py` | One run = one (critic, cache size, seed); writes `runs/` <!-- verify in T6b --> |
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

## 3. Critic interface and registry

| `Critic` contract | Rule |
|---|---|
| `uses_priv` | class attribute; if True the trainer passes `priv_obs`, else `None` |
| `__init__(hidden)` | only `hidden`, so every critic is built the same way and has the same width |
| `forward(actor_obs, priv_obs)` | returns value `[B]`; `priv_obs` is `None` when `uses_priv` is False |
| units | values are in **scaled** return units (`return * (1 - gamma)`, about -0.5) |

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
5. Train: `python -m scripts.train --critic privileged --cache-size 64 --seed 0`. <!-- verify in T6b -->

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

**Why `lam = 1`.** Then `gae_t = G_t - V(s_t)`, the Monte Carlo return minus the critic's value.
The critic is a pure baseline: it changes the variance of the gradient, never its expected value.
That is exactly what H1 measures, and it keeps the gradient unbiased for both critics.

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
Critic loss: MSE(value, return).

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

Planned metric signatures in `agent/metrics.py` (until Person C lands them, `train.py` uses
small local fallbacks): `explained_variance(values, returns) -> float` and
`gradient_variance(agent, n_batches=16, batch_size=...) -> float`. <!-- verify in T6b -->

**Batch dict keys** (from `RolloutBuffer.minibatches` / `sample`, flattened over `[T, N]`):

| Key | Shape | Meaning |
|---|---|---|
| `actor`, `priv` | `[B, C, ACTOR_DIM]`, `[B, C, PRIV_DIM]` | past features; future features (only if the buffer stores `priv`) |
| `action` | `[B]` int64 | evicted slot |
| `logp` | `[B]` | log-prob of the action under the rollout policy |
| `value` | `[B]` | critic value at collection time (scaled) |
| `advantage` | `[B]` | `ret - value` |
| `return` | `[B]` | critic regression target |

**CSV** `runs/{critic}_c{C}_s{seed}.csv`, one row per update; blank cells when a metric was not
computed that update: `update`, `decisions`, `requests`, `wall_time`, `policy_loss`, `value_loss`,
`entropy`, `kl`, `clipfrac`, `explained_var`, `train_miss_ratio`, `eval_miss_ratio`, `grad_var`. <!-- verify in T6b -->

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
| `ppo.clip`, `ppo.lam` | PPO ratio clip; GAE lambda (1 = critic is a pure baseline) |
| `ppo.actor_lr`, `ppo.critic_lr` | Adam learning rates of the two optimizers |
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
python -m scripts.train --critic standard --cache-size 64 --seed 0 [--device auto] [--total-decisions N] [--config config.yaml]
```
<!-- verify in T6b: train.py CLI flags -->

- **Device:** `auto` uses cuda if available, otherwise cpu. MPS is opt-in (`--device mps`),
  because small MLPs are often faster on CPU.
- **Outputs:** `runs/{critic}_c{C}_s{seed}.csv` (one row per update) and `runs/{critic}_c{C}_s{seed}.pt`
  (checkpoint every `checkpoint_every` updates and at the end). A missing trace is generated and saved. <!-- verify in T6b -->

## 8. Tests (`tests_agent/`)

Run with `python -m pytest tests_agent -q`. Main checks:

- [x] `config.yaml` has every required key, a budget for C = 64, 256, 1024, and `rollout_decisions % n_envs == 0`
- [x] `validate_config` rejects a missing key; stub signatures match the contracts
- [x] every `CRITICS` entry subclasses `Critic`; `make_critic("nope")` raises
- [ ] shapes at C = 8, 64, 1024; permuting slots permutes logits and leaves every critic's value unchanged
- [ ] `priv` cannot change the actor's output (closes the box in `sim/DESIGN.md`); critics with `uses_priv = False` ignore it
- [ ] initial actor entropy near `log C`; `update` changes both networks and lowers value loss on a fixed buffer
- [ ] `lam = 1` advantages equal the direct discounted sum; truncation stops accumulation; `lam = 0` gives the TD error
- [ ] `store_priv` allocation; `minibatches` covers every index once; `sample(n)` returns n rows; reward scale applied
- [ ] `act` log-probs match the actor; `next_value == V(final_obs)` on truncated steps; first minibatch has ratio 1
- [ ] `policy_gradient` changes no weights; `as_policy` works with `evaluate`; `state_dict` round-trips
- [ ] (slow) at C = 8, eval miss ratio drops clearly below Random toward LRU
- [ ] `train.py` smoke run writes the CSV and checkpoint; same seed gives the same first row
