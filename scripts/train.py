"""Train PPO for one (arm, cache size, seed); log one CSV row per update.

Usage:
    python -m scripts.train --critic standard --cache-size 64 --seed 0 [--device auto]
        [--total-decisions N] [--config config.yaml] [--out-dir runs]

--critic is the experiment arm (agent.ppo.ARMS): standard, privileged, mixed (privileged critic as the
baseline, standard as the bootstrap: variance effect only) or reverse (standard baseline, privileged
bootstrap: better-guess effect only).

Writes {out_dir}/{critic}_c{C}_s{seed}.csv (one row per update, flushed as it goes; blank cell =
metric not computed that update) and the checkpoint {out_dir}/{critic}_c{C}_s{seed}.pt.
value_loss / explained_var are for the baseline critic; value_loss_boot / explained_var_boot are for
the separate bootstrap critic and only filled for "mixed" and "reverse".
The trace is data/trace_c{C}_s0.npz (generated and saved if missing). --workload trains on another
sim.traces.WORKLOADS trace instead (data/trace_{workload}_c{C}_s0.npz) and writes to runs/{workload}/.
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch

from agent.config import load_config
from agent.ppo import ARMS, PPOAgent, RolloutBuffer
from sim.cache_env import VecCacheEnv
from sim.policies import evaluate
from sim.traces import WORKLOADS, Trace, load_trace, make_trace, save_trace, trace_path

try:
    from agent.metrics import explained_variance, gradient_variance
except ImportError:
    def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
        """1 - Var(returns - values) / Var(returns); nan if Var(returns) == 0."""
        v, r = values.flatten().double(), returns.flatten().double()
        var_r = r.var(correction=0).item()
        return float("nan") if var_r == 0 else 1 - (r - v).var(correction=0).item() / var_r

    def gradient_variance(agent: PPOAgent, n_batches: int = 16, batch_size: int = 2048) -> float:
        """Trace of the covariance of the policy gradient over n_batches random minibatches."""
        size = min(batch_size, agent.buffer.n_steps * agent.buffer.n_envs)
        grads = torch.stack([agent.policy_gradient(agent.buffer.sample(size)) for _ in range(n_batches)])
        return float(grads.var(dim=0, correction=0).sum().item())

COLUMNS = ("update", "decisions", "requests", "wall_time", "policy_loss", "value_loss", "entropy", "kl",
           "clipfrac", "explained_var", "bootstrap_weight", "rollout_miss_ratio", "train_miss_ratio",
           "eval_miss_ratio", "grad_var", "value_loss_boot", "explained_var_boot")


def bootstrap_weight(buf: RolloutBuffer) -> float:
    """Mean over [T, N] of the fraction of each return target's discount mass that comes from the
    critic's bootstrap: w_t = discount_t * (1 if trunc_t or t == T-1 else w_{t+1})."""
    w = torch.ones(buf.n_envs, dtype=torch.float64, device=buf.device)
    total = 0.0
    for t in reversed(range(buf.n_steps)):
        w = buf.discount[t].double() * torch.where(buf.trunc[t], torch.ones_like(w), w)
        total += w.sum().item()
    return total / (buf.n_steps * buf.n_envs)


def rollout_requests(buf: RolloutBuffer, gamma: float) -> int:
    """Trace requests covered by the rollout: sum of dt, recovered from discount = gamma ** dt."""
    return round(buf.discount.double().log().sum().item() / math.log(gamma))


def get_trace(cfg: dict, cache_size: int, workload: str = "base") -> Trace:
    path = trace_path(cache_size, workload=workload)
    if os.path.exists(path):
        return load_trace(path)
    print(f"{path} not found; generating {cfg['trace_len']} requests (workload {workload}, seed 0)", flush=True)
    t0 = time.time()
    trace = make_trace(cfg["trace_len"], cache_size, seed=0, workload=workload)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_trace(path, trace)
    print(f"saved {path} ({time.time() - t0:.1f}s)")
    return trace


def default_out_dir(workload: str = "base") -> str:
    """runs/ for the base workload (the main experiment), runs/{workload}/ for any other, so runs on
    different workloads never share a folder (evaluate.py summary works on one folder at a time)."""
    return "runs" if workload == "base" else os.path.join("runs", workload)


def train(cfg: dict, critic: str, cache_size: int, seed: int, device: str = "cpu", out_dir: str = "runs",
          trace: Trace | None = None, total_decisions: int | None = None, workload: str = "base") -> str:
    """One training run on sim.traces.WORKLOADS[workload] (ignored if `trace` is given). Returns the CSV path."""
    C, log, p = cache_size, cfg["log"], cfg["ppo"]
    trace = get_trace(cfg, C, workload) if trace is None else trace
    total_decisions = cfg["total_decisions"][C] if total_decisions is None else total_decisions
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = PPOAgent(C, critic, cfg, device)
    venv = VecCacheEnv(trace, C, cfg["n_envs"], seed=seed, episode_len=cfg["episode_len"])
    obs, _ = venv.reset()

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{critic}_c{C}_s{seed}")
    csv_path, ckpt_path = stem + ".csv", stem + ".pt"
    n_updates = math.ceil(total_decisions / p["rollout_decisions"])
    decisions = requests = 0
    t0 = time.time()

    def checkpoint(u: int) -> None:
        torch.save({"agent": agent.state_dict(), "cfg": cfg, "update": u, "seed": seed,
                    "decisions": decisions, "workload": workload}, ckpt_path)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for u in range(1, n_updates + 1):
            obs, episodes = agent.collect_rollout(venv, obs)
            stats = agent.update()
            buf = agent.buffer
            n_dec, n_req = buf.n_steps * buf.n_envs, rollout_requests(buf, agent.gamma)
            decisions += n_dec
            requests += n_req
            row = {"update": u, "decisions": decisions, "requests": requests, **stats,
                   "explained_var": explained_variance(buf.value, buf.ret),
                   "bootstrap_weight": bootstrap_weight(buf),
                   "rollout_miss_ratio": n_dec / n_req}   # every decision is a miss
            if agent.separate_boot:
                row["explained_var_boot"] = explained_variance(buf.boot_value, buf.ret)
            if episodes:
                row["train_miss_ratio"] = float(np.mean([e["miss_ratio"] for e in episodes]))
            if u % log["gradvar_every"] == 0:
                row["grad_var"] = gradient_variance(agent, log["gradvar_batches"], log["gradvar_batch_size"])
            if u % log["eval_every"] == 0 or u == n_updates:
                row["eval_miss_ratio"] = evaluate(trace, C, agent.as_policy(), n_episodes=log["eval_episodes"],
                                                  episode_len=cfg["episode_len"])
            row["wall_time"] = time.time() - t0
            writer.writerow(row)
            f.flush()
            if "eval_miss_ratio" in row:
                print(f"update {u}/{n_updates}  decisions {decisions}  eval_miss {row['eval_miss_ratio']:.4f}  "
                      f"ev {row['explained_var']:.3f}  kl {stats['kl']:.4f}  {row['wall_time']:.0f}s", flush=True)
            if u % log["checkpoint_every"] == 0:
                checkpoint(u)
    checkpoint(n_updates)
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train PPO for one (arm, cache size, seed).")
    ap.add_argument("--critic", choices=sorted(ARMS), required=True,
                    help="experiment arm: standard, privileged, mixed (privileged baseline only), "
                         "reverse (privileged bootstrap only)")
    ap.add_argument("--cache-size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--total-decisions", type=int, default=None, help="override cfg total_decisions[C]")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workload", choices=list(WORKLOADS), default="base",
                    help="training trace (sim.traces.WORKLOADS); e.g. pred_p0 / pred_p05 / pred_p1")
    ap.add_argument("--out-dir", default=None, help="default: runs (base) or runs/{workload}")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    path = train(load_config(args.config), args.critic, args.cache_size, args.seed, device=device,
                 out_dir=args.out_dir or default_out_dir(args.workload), total_decisions=args.total_decisions,
                 workload=args.workload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
