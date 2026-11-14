"""Throughput benchmark: env stepping, network cost, and estimated training time per budget.

Usage:
    python -m scripts.bench_env                          # C in (64, 256, 1024), ~200 steps per env
    python -m scripts.bench_env --cache-sizes 64 256 --steps 500

Traces are generated in memory (n=300k, enough for one 20k-request episode window).
The networks are dummies with the planned shapes (agent/ is not imported):
    per-slot encoder Linear(F,64)-ReLU-Linear(64,64)-ReLU, mean+max pooling over slots
    actor head per slot MLP(192->64->1); critic head MLP(128->64->1)
The critic is timed with F = ACTOR_DIM + PRIV_DIM (privileged critic, the more expensive one).
"""
import argparse
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from sim.cache_env import ACTOR_DIM, PRIV_DIM, CacheEnv, VecCacheEnv
from sim.traces import make_trace

N_ENVS, EPISODE_LEN, HIDDEN = 32, 20_000, 64
ROLLOUT, EPOCHS, MINIBATCH = 8192, 4, 2048
BUDGETS = (1_000_000, 2_000_000, 5_000_000, 10_000_000)
RUNS_PER_C = 18 // 3  # 2 critics x 3 seeds


# ---------------------------------------------------------------------- env

def bench_vec(trace, C: int, steps: int) -> float:
    """Decisions/sec of VecCacheEnv with random actions."""
    venv = VecCacheEnv(trace, C, n_envs=N_ENVS, seed=0, episode_len=EPISODE_LEN)
    venv.reset()
    rng = np.random.default_rng(0)
    for _ in range(max(steps // 10, 5)):  # warmup
        venv.step(rng.integers(C, size=N_ENVS))
    t0 = time.perf_counter()
    for _ in range(steps):
        venv.step(rng.integers(C, size=N_ENVS))
    return N_ENVS * steps / (time.perf_counter() - t0)


def bench_single(trace, C: int, n: int) -> dict:
    """Per-decision microseconds on one CacheEnv: advance (hit loop), observe, step."""
    env = CacheEnv(trace, C, episode_len=EPISODE_LEN)
    rng = np.random.default_rng(0)
    acts = rng.integers(C, size=n)

    def timed(fn):
        env.reset(seed=0)
        t0 = time.perf_counter()
        for a in acts:
            if fn(a):
                env.reset()
        return (time.perf_counter() - t0) / n * 1e6

    adv = timed(lambda a: env.advance(a)[2])
    stp = timed(lambda a: env.step(a)[3])
    env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(n):
        env.observe()
    obs = (time.perf_counter() - t0) / n * 1e6
    return {"advance": adv, "observe": obs, "step": stp}


# ---------------------------------------------------------------------- networks

def mlp(*dims: int) -> nn.Sequential:
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class Actor(nn.Module):
    def __init__(self, f: int = ACTOR_DIM, h: int = HIDDEN):
        super().__init__()
        self.enc = nn.Sequential(mlp(f, h, h), nn.ReLU())
        self.head = mlp(3 * h, h, 1)

    def forward(self, x):                                  # x: [B, C, F] -> logits [B, C]
        e = self.enc(x)
        g = torch.cat([e.mean(1), e.amax(1)], -1)
        return self.head(torch.cat([e, g.unsqueeze(1).expand(-1, e.shape[1], -1)], -1)).squeeze(-1)


class Critic(nn.Module):
    def __init__(self, f: int = ACTOR_DIM + PRIV_DIM, h: int = HIDDEN):
        super().__init__()
        self.enc = nn.Sequential(mlp(f, h, h), nn.ReLU())
        self.head = mlp(2 * h, h, 1)

    def forward(self, x):                                  # x: [B, C, F] -> values [B]
        e = self.enc(x)
        return self.head(torch.cat([e.mean(1), e.amax(1)], -1)).squeeze(-1)


def mps_works() -> bool:
    """MPS can abort the whole process (native exception) on some torch/macOS combos: probe in a child."""
    if not torch.backends.mps.is_available():
        return False
    probe = "import torch; torch.nn.Linear(5, 4).to('mps')(torch.rand(8, 5, device='mps')).sum().item()"
    return subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()


def bench_nets(C: int, dev: str) -> tuple[float, float]:
    """(seconds per acting forward on [32, C, .] incl. host->device copy, seconds per PPO update)."""
    torch.manual_seed(0)
    actor, critic = Actor().to(dev), Critic().to(dev)
    xa = np.random.rand(N_ENVS, C, ACTOR_DIM).astype(np.float32)
    xc = np.random.rand(N_ENVS, C, ACTOR_DIM + PRIV_DIM).astype(np.float32)

    def act():
        with torch.no_grad():
            logits = actor(torch.from_numpy(xa).to(dev))
            a = torch.distributions.Categorical(logits=logits).sample()
            v = critic(torch.from_numpy(xc).to(dev))
            return a.cpu(), v.cpu()                        # .cpu() forces a sync

    for _ in range(5):
        act()
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        act()
    t_act = (time.perf_counter() - t0) / n

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
    Xa = torch.rand(ROLLOUT, C, ACTOR_DIM, device=dev)
    Xc = torch.rand(ROLLOUT, C, ACTOR_DIM + PRIV_DIM, device=dev)
    A = torch.randint(C, (ROLLOUT,), device=dev)
    R = torch.randn(ROLLOUT, device=dev)

    def minibatch(idx):
        logp = torch.log_softmax(actor(Xa[idx]), -1)
        loss_a = -(logp.gather(1, A[idx, None]).squeeze(1) * R[idx]).mean() \
                 - 0.01 * -(logp.exp() * logp).sum(-1).mean()
        loss_c = (critic(Xc[idx]) - R[idx]).pow(2).mean()
        opt_a.zero_grad(); opt_c.zero_grad()
        (loss_a + loss_c).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        opt_a.step(); opt_c.step()

    minibatch(torch.arange(MINIBATCH, device=dev))         # warmup
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        perm = torch.randperm(ROLLOUT, device=dev)
        for i in range(0, ROLLOUT, MINIBATCH):
            minibatch(perm[i:i + MINIBATCH])
    sync(dev)
    return t_act, time.perf_counter() - t0


# ---------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-sizes", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--steps", type=int, default=200, help="measured VecCacheEnv steps per env")
    p.add_argument("--trace-len", type=int, default=300_000)
    args = p.parse_args()

    mps = "ok" if mps_works() else "detected but crashes" if torch.backends.mps.is_available() else "unavailable"
    devices = ["cpu"] + (["mps"] if mps == "ok" else [])
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}, devices={devices}, MPS {mps}")

    env_rows, net_rows, est = [], [], []
    for C in args.cache_sizes:
        trace = make_trace(args.trace_len, C, seed=0)
        dps = bench_vec(trace, C, args.steps)
        s = bench_single(trace, C, n=N_ENVS * args.steps // 4)
        env_rows.append((C, dps, s))
        for dev in devices:
            t_act, t_upd = bench_nets(C, dev)
            net_rows.append((C, dev, t_act, t_upd))
            t_env = ROLLOUT / dps
            t_fwd = ROLLOUT / N_ENVS * t_act
            per_update = t_env + t_fwd + t_upd
            est.append((C, dev, t_env, t_fwd, t_upd, ROLLOUT / per_update))
        print(f"  done C={C}", flush=True)

    print("\n== Env throughput (random actions) ==")
    print(f"{'C':>5} | {'vec dec/s':>9} | {'advance us':>10} | {'observe us':>10} | {'step us':>8} | {'observe %':>9}")
    for C, dps, s in env_rows:
        print(f"{C:>5} | {dps:>9.0f} | {s['advance']:>10.1f} | {s['observe']:>10.1f} | {s['step']:>8.1f} |"
              f" {100 * s['observe'] / (s['advance'] + s['observe']):>8.0f}%")

    print("\n== Network cost (actor + privileged critic) ==")
    print(f"{'C':>5} | {'dev':>4} | {'act fwd [32,C] ms':>17} | {'PPO update s':>12}")
    for C, dev, t_act, t_upd in net_rows:
        print(f"{C:>5} | {dev:>4} | {1e3 * t_act:>17.2f} | {t_upd:>12.2f}")

    print(f"\n== Estimated training speed (per update of {ROLLOUT} decisions; one process) ==")
    hdr = " | ".join(f"{b // 1_000_000:>3}M h" for b in BUDGETS)
    print(f"{'C':>5} | {'dev':>4} | {'env s':>6} | {'fwd s':>6} | {'upd s':>6} | {'dec/s':>6} | {hdr}")
    for C, dev, t_env, t_fwd, t_upd, rate in est:
        hrs = " | ".join(f"{b / rate / 3600:>6.2f}" for b in BUDGETS)
        print(f"{C:>5} | {dev:>4} | {t_env:>6.2f} | {t_fwd:>6.2f} | {t_upd:>6.2f} | {rate:>6.0f} | {hrs}")

    print(f"\n== All 18 runs ({RUNS_PER_C} per C), sequential hours, same budget for every C ==")
    for dev in devices:
        rates = {C: r for C, d, *_, r in est if d == dev}
        tot = " | ".join(f"{sum(RUNS_PER_C * b / r for r in rates.values()) / 3600:>6.1f}" for b in BUDGETS)
        print(f"{dev:>4} | {hdr}\n     | {tot}")
    print("Runs are independent: on k free cores (CPU) wall time is roughly total / k "
          "(set torch threads to 1-2 per run); MPS is shared by all runs.")


if __name__ == "__main__":
    main()
