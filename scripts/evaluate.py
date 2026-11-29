"""Evaluate baseline policies and trained agents on held-out trace segments.

Every number here uses the SAME eval windows and settings as the in-training eval in scripts/train.py
(eval split, cfg log.eval_episodes windows of cfg episode_len requests, seed 0), so baselines,
checkpoints and the CSV's eval_miss_ratio column are directly comparable.

    python -m scripts.evaluate baselines [--cache-sizes 64 256 1024]      -> {out}/baselines.csv
    python -m scripts.evaluate checkpoint runs/privileged_c64_s0.pt       -> greedy miss ratio
    python -m scripts.evaluate summary [--runs-dir runs] [--smooth 3] [--rule stay|first]  -> {runs}/summary.csv
    python -m scripts.evaluate shift [--critics privileged standard] [--workloads ...] [--workers N]
                                                                           -> {runs}/shift.csv

shift (train/test shift): every trained actor (trained on "base" at its own C) is run greedily on
    - "base" at every test C (cache-size shift; test C = train C reproduces the normal eval), and
    - every other sim.traces.WORKLOADS entry at test C = train C (access-pattern shift; --all-pairs: every C).
Each row also has LRU / ARC / Belady on the same test trace and gap_closed = (LRU - miss) / (LRU - Belady).

summary, per run ({critic}_c{C}_s{seed}.csv):
    final_eval      eval_miss_ratio at the last update
    last3           mean of the last 3 evals (less noisy than a single greedy eval)
    gap_closed      (LRU - last3) / (LRU - Belady): 0 = LRU, 1 = Belady
    auc             mean eval_miss_ratio over all evals (area under the learning curve; lower = faster)
    decisions_to_target, requests_to_target
                    when the run reaches the target and STAYS there: the first eval after which the
                    mean of the last `smooth` evals is <= target at every later eval (blank = never).
                    --rule first counts the first time it gets there instead (early dips count).
    expl_var_last50 mean explained_var over the last 50 updates
    grad_var_median median grad_var over the run
and per cache size: speedup = mean decisions_to_target (standard) / (privileged). A run that never
reaches the target counts as its full budget (censored), so the speedup is then only a bound.
If "mixed" runs exist (privileged baseline + standard bootstrap), also standard / mixed: the speedup
from the baseline alone (variance reduction, H1); with "reverse" runs (standard baseline + privileged
bootstrap), also standard / reverse: the speedup from the better bootstrap alone.
"""
import argparse
import csv
import os
import re

import numpy as np
import torch

from agent.config import load_config
from agent.ppo import PPOAgent
from scripts.train import get_trace
from sim.policies import POLICIES, Policy, evaluate, target_miss_ratio
from sim.traces import WORKLOADS, Trace

RUN_RE = re.compile(r"^(?P<critic>\w+?)_c(?P<C>\d+)_s(?P<seed>\d+)\.csv$")
BASELINE_COLUMNS = ("cache_size", "policy", "miss_ratio", "n_episodes", "episode_len")
SUMMARY_COLUMNS = ("critic", "cache_size", "seed", "updates", "decisions", "final_eval", "last3", "gap_closed",
                   "auc", "decisions_to_target", "requests_to_target", "expl_var_last50", "grad_var_median")


def eval_kwargs(cfg: dict) -> dict:
    """The settings train.py evaluates with; use these for everything so numbers are comparable."""
    return {"n_episodes": cfg["log"]["eval_episodes"], "episode_len": cfg["episode_len"]}


# ------------------------------------------------------------------ baselines

def baseline_miss_ratios(trace: Trace, cache_size: int, cfg: dict,
                         policies: dict[str, Policy] | None = None) -> dict[str, float]:
    """{policy name: mean eval miss ratio} on the fixed eval windows."""
    policies = POLICIES if policies is None else policies
    return {name: evaluate(trace, cache_size, pol, **eval_kwargs(cfg)) for name, pol in policies.items()}


def write_baselines(path: str, results: dict[int, dict[str, float]], cfg: dict) -> None:
    kw = eval_kwargs(cfg)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BASELINE_COLUMNS)
        w.writeheader()
        for C, res in sorted(results.items()):
            for name, mr in res.items():
                w.writerow({"cache_size": C, "policy": name, "miss_ratio": mr, **kw})


def read_baselines(path: str) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["cache_size"]), {})[r["policy"]] = float(r["miss_ratio"])
    return out


def get_baselines(cache_sizes, cfg: dict, path: str, workload: str = "base") -> dict[int, dict[str, float]]:
    """Baselines for the given cache sizes, read from `path` if present, computing (and saving) any missing.
    Only reuses a cached file computed with the same eval settings. One file per workload (the caller
    picks the path; runs on a workload live in their own folder, and so does its baselines.csv)."""
    have: dict[int, dict[str, float]] = {}
    if os.path.exists(path):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        kw = eval_kwargs(cfg)
        if all(int(r["n_episodes"]) == kw["n_episodes"] and int(r["episode_len"]) == kw["episode_len"] for r in rows):
            have = read_baselines(path)
    missing = [C for C in cache_sizes if C not in have]
    for C in missing:
        print(f"computing baselines for C={C} (workload {workload}) ...", flush=True)
        have[C] = baseline_miss_ratios(get_trace(cfg, C, workload), C, cfg)
    if missing:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_baselines(path, have, cfg)
    return have


def target_for(baselines: dict[str, float]) -> float:
    return target_miss_ratio(baselines["lru"], baselines["arc"])


# ------------------------------------------------------------------ checkpoints

def load_agent(path: str, device: str = "cpu") -> tuple[PPOAgent, dict]:
    """Rebuild a PPOAgent from a train.py checkpoint (critic and cache size are read from the file)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["agent"]
    agent = PPOAgent(state["cache_size"], state["critic_name"], ckpt["cfg"], device)
    agent.load_state_dict(state)
    return agent, ckpt


def evaluate_checkpoint(path: str, trace: Trace | None = None, n_episodes: int | None = None,
                        device: str = "cpu") -> float:
    """Greedy miss ratio of a checkpoint's actor on the eval windows (train.py's settings by default), on
    the workload it was trained on unless `trace` is given."""
    agent, ckpt = load_agent(path, device)
    cfg, C = ckpt["cfg"], agent.cache_size
    kw = eval_kwargs(cfg)
    if n_episodes is not None:
        kw["n_episodes"] = n_episodes
    trace = get_trace(cfg, C, ckpt.get("workload", "base")) if trace is None else trace
    return evaluate(trace, C, agent.as_policy(), **kw)


# ------------------------------------------------------------------ train/test shift

CKPT_RE = re.compile(r"^(?P<critic>\w+?)_c(?P<C>\d+)_s(?P<seed>\d+)\.pt$")
SHIFT_REFS = ("lru", "arc", "belady")
SHIFT_COLUMNS = ("critic", "train_C", "seed", "workload", "test_C", "shifted", "miss_ratio", *SHIFT_REFS,
                 "gap_closed")
SHIFT_WORKLOADS = [w for w in WORKLOADS if not w.startswith("pred_")]   # pred_* belong to the predictability exp.
SHIFT_BASELINE_COLUMNS =("workload", "cache_size", *SHIFT_REFS, "n_episodes", "episode_len")


def load_actor(path: str, test_C: int, device: str = "cpu") -> tuple[PPOAgent, dict]:
    """A checkpoint's actor inside a fresh PPOAgent for cache size test_C. Works for any C: the actor
    applies one MLP to every slot, so its weights don't depend on C. Only the actor is loaded (the
    critics are not needed to act, and load_state_dict refuses a different cache size)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["agent"]
    agent = PPOAgent(test_C, state["critic_name"], ckpt["cfg"], device)
    agent.actor.load_state_dict(state["actor"])
    return agent, ckpt


def find_checkpoints(runs_dir: str) -> list[tuple[str, int, int, str]]:
    """[(critic, train C, seed, .pt path)] for every train.py checkpoint in runs_dir, sorted."""
    out = []
    for name in os.listdir(runs_dir):
        m = CKPT_RE.match(name)
        if m:
            out.append((m["critic"], int(m["C"]), int(m["seed"]), os.path.join(runs_dir, name)))
    return sorted(out)


def shift_jobs(ckpts: list[tuple[str, int, int, str]], workloads: list[str], test_sizes: list[int],
               all_pairs: bool = False) -> list[tuple[str, int, int, str, str, int]]:
    """[(critic, train C, seed, path, workload, test C)]. The cache-size shift is run on "base" (every test C);
    the other workloads only at test C = train C, unless all_pairs. Sorted by (workload, test C) so each
    worker mostly reuses the trace it already loaded."""
    jobs = [(critic, tC, seed, path, w, C)
            for critic, tC, seed, path in ckpts for w in workloads for C in test_sizes
            if w == "base" or C == tC or all_pairs]
    return sorted(jobs, key=lambda j: (j[4], j[5], j[0], j[1], j[2]))


def shift_baselines(trace: Trace, cache_size: int, cfg: dict) -> dict[str, float]:
    """LRU / ARC / Belady miss ratios on the eval windows of one test trace."""
    return baseline_miss_ratios(trace, cache_size, cfg, {k: POLICIES[k] for k in SHIFT_REFS})


def shift_row(job: tuple[str, int, int, str, str, int], trace: Trace, refs: dict[str, float], cfg: dict,
              n_episodes: int | None = None) -> dict:
    """Greedy miss ratio of one checkpoint's actor on (workload, test C), with the references and gap closed."""
    critic, train_C, seed, path, workload, test_C = job
    agent, _ = load_actor(path, test_C)
    kw = eval_kwargs(cfg)
    if n_episodes is not None:
        kw["n_episodes"] = n_episodes
    mr = evaluate(trace, test_C, agent.as_policy(), **kw)
    return {"critic": critic, "train_C": train_C, "seed": seed, "workload": workload, "test_C": test_C,
            "shifted": int(workload != "base" or test_C != train_C), "miss_ratio": mr, **refs,
            "gap_closed": (refs["lru"] - mr) / (refs["lru"] - refs["belady"])}


# multiprocessing workers (spawned processes: each keeps its own small trace cache)
_WORKER_TRACES: dict[tuple[str, int], Trace] = {}


def _init_worker() -> None:
    torch.set_num_threads(1)          # one process per core; no thread oversubscription


def _worker_trace(cfg: dict, workload: str, C: int) -> Trace:
    key = (workload, C)
    if key not in _WORKER_TRACES:
        if len(_WORKER_TRACES) >= 2:  # a 2M-request trace is ~32 MB; keep at most two per worker
            _WORKER_TRACES.pop(next(iter(_WORKER_TRACES)))
        _WORKER_TRACES[key] = get_trace(cfg, C, workload)
    return _WORKER_TRACES[key]


def _baseline_task(args) -> tuple[str, int, dict[str, float]]:
    cfg, workload, C = args
    return workload, C, shift_baselines(_worker_trace(cfg, workload, C), C, cfg)


def _shift_task(args) -> dict:
    cfg, job, refs, n_episodes = args
    return shift_row(job, _worker_trace(cfg, job[4], job[5]), refs, cfg, n_episodes)


def _map(fn, tasks: list, workers: int):
    """fn over tasks, in a spawned process pool if workers > 1; yields results as they finish."""
    if workers <= 1:
        _init_worker()
        yield from map(fn, tasks)
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        yield from pool.imap_unordered(fn, tasks)


def _read_shift_baselines(path: str, cfg: dict) -> dict[tuple[str, int], dict[str, float]]:
    if not os.path.exists(path):
        return {}
    kw = eval_kwargs(cfg)
    with open(path) as f:
        return {(r["workload"], int(r["cache_size"])): {k: float(r[k]) for k in SHIFT_REFS}
                for r in csv.DictReader(f)
                if int(r["n_episodes"]) == kw["n_episodes"] and int(r["episode_len"]) == kw["episode_len"]}


def run_shift(cfg: dict, runs_dir: str, critics: list[str], workloads: list[str], test_sizes: list[int],
              train_sizes: list[int] | None = None, seeds: list[int] | None = None, all_pairs: bool = False,
              workers: int = 1, n_episodes: int | None = None, out: str | None = None) -> list[dict]:
    """Evaluate trained actors on test settings they were not trained on. Writes {runs_dir}/shift.csv
    (one row per checkpoint x test setting) and {runs_dir}/shift_baselines.csv (reused next time).
    Missing test traces are generated into data/ first (by the baseline step)."""
    if n_episodes is not None:        # same windows for the agents and the baselines (and the baseline cache)
        cfg = {**cfg, "log": {**cfg["log"], "eval_episodes": n_episodes}}
        n_episodes = None
    ckpts =[c for c in find_checkpoints(runs_dir)
             if c[0] in critics and (train_sizes is None or c[1] in train_sizes)
             and (seeds is None or c[2] in seeds)]
    if not ckpts:
        raise SystemExit(f"no matching {{critic}}_c{{C}}_s{{seed}}.pt checkpoints in {runs_dir}")
    jobs = shift_jobs(ckpts, workloads, test_sizes, all_pairs)

    base_path = os.path.join(runs_dir, "shift_baselines.csv")
    refs = _read_shift_baselines(base_path, cfg)
    todo = sorted({(j[4], j[5]) for j in jobs} - set(refs))
    if todo:
        print(f"baselines for {len(todo)} test settings ({workers} workers) ...", flush=True)
        for w, C, r in _map(_baseline_task, [(cfg, w, C) for w, C in todo], workers):
            refs[(w, C)] = r
            print(f"  {w:11s} C={C:<5d} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        kw = eval_kwargs(cfg)
        with open(base_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=SHIFT_BASELINE_COLUMNS)
            wr.writeheader()
            wr.writerows({"workload": w, "cache_size": C, **r, **kw} for (w, C), r in sorted(refs.items()))

    print(f"evaluating {len(jobs)} (checkpoint, test setting) pairs ...", flush=True)
    rows = []
    for k, row in enumerate(_map(_shift_task, [(cfg, j, refs[(j[4], j[5])], n_episodes) for j in jobs],
                                 workers), 1):
        rows.append(row)
        if k % 10 == 0 or k == len(jobs):
            print(f"  {k}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["workload"], r["critic"], r["train_C"], r["test_C"], r["seed"]))
    out = out or os.path.join(runs_dir, "shift.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=SHIFT_COLUMNS)
        wr.writeheader()
        wr.writerows(rows)
    _print_shift(rows)
    print(f"wrote {out}")
    return rows


def _print_shift(rows: list[dict]) -> None:
    """Seed-mean miss ratio and gap closed per (workload, critic, train C, test C)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["workload"], r["critic"], r["train_C"], r["test_C"]), []).append(r)
    print(f"\n{'workload':11s} {'critic':11s} {'train C':>7s} {'test C':>6s} {'miss':>6s} {'LRU':>6s} "
          f"{'Belady':>6s} {'gap':>6s} {'n':>2s}")
    for (w, critic, tC, C), rs in groups.items():
        m = lambda k: np.mean([r[k] for r in rs])
        print(f"{w:11s} {critic:11s} {tC:7d} {C:6d} {m('miss_ratio'):6.3f} {m('lru'):6.3f} {m('belady'):6.3f} "
              f"{m('gap_closed'):6.2f} {len(rs):2d}")


# ------------------------------------------------------------------ run summaries

def load_run(path: str) -> dict[str, np.ndarray]:
    """A train.py CSV as {column: float array}; blank cells are nan."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}


def evals(run: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(decisions, requests, eval_miss_ratio) at the updates where an eval ran."""
    m = ~np.isnan(run["eval_miss_ratio"])
    return run["decisions"][m], run["requests"][m], run["eval_miss_ratio"][m]


def steps_to_target(run: dict[str, np.ndarray], target: float, smooth: int = 3,
                    rule: str = "stay") -> tuple[float, float] | None:
    """(decisions, requests) when the run reaches the target, or None if it never does.

    Each eval is smoothed as the mean of the last `smooth` evals (smooth = 1: raw greedy evals).
    rule = "stay":  the first eval after which the smoothed curve is <= target at EVERY later eval
                    (a run that dips below early and then gets worse again does not count).
    rule = "first": the first eval where the smoothed curve is <= target.
    """
    if smooth < 1:
        raise ValueError(f"smooth must be >= 1, got {smooth}")
    if rule not in ("stay", "first"):
        raise ValueError(f"rule must be 'stay' or 'first', got {rule!r}")
    dec, req, mr = evals(run)
    ok = [mr[i - smooth + 1:i + 1].mean() <= target for i in range(smooth - 1, len(mr))]
    if rule == "first":
        hit = next((k for k, good in enumerate(ok) if good), None)
    else:
        hit = None
        for k in range(len(ok) - 1, -1, -1):     # walk back from the end while still below target
            if not ok[k]:
                break
            hit = k
    if hit is None:
        return None
    i = hit + smooth - 1
    return float(dec[i]), float(req[i])


def summarize_run(run: dict[str, np.ndarray], baselines: dict[str, float], smooth: int = 3,
                  rule: str = "stay") -> dict:
    _, _, mr = evals(run)
    if len(mr) == 0:
        raise ValueError("run has no evals yet")
    lru, bel = baselines["lru"], baselines["belady"]
    last3 = float(mr[-3:].mean())
    hit = steps_to_target(run, target_for(baselines), smooth, rule)
    gv = run["grad_var"][~np.isnan(run["grad_var"])]
    return {"updates": int(run["update"][-1]), "decisions": int(run["decisions"][-1]),
            "final_eval": float(mr[-1]), "last3": last3, "gap_closed": (lru - last3) / (lru - bel),
            "auc": float(mr.mean()),
            "decisions_to_target": hit[0] if hit else None, "requests_to_target": hit[1] if hit else None,
            "expl_var_last50": float(np.nanmean(run["explained_var"][-50:])),
            "grad_var_median": float(np.median(gv)) if len(gv) else None}


def find_runs(runs_dir: str) -> list[tuple[str, int, int, str]]:
    """[(critic, cache_size, seed, csv path)] for every train.py CSV in runs_dir, sorted."""
    out = []
    for name in os.listdir(runs_dir):
        m = RUN_RE.match(name)
        if m:
            out.append((m["critic"], int(m["C"]), int(m["seed"]), os.path.join(runs_dir, name)))
    return sorted(out)


ARM_ORDER = ("standard", "privileged", "mixed", "reverse")


def speedup(rows: list[dict], other: str = "privileged") -> dict:
    """standard / `other` mean decisions_to_target for one cache size. Unreached runs count as
    their full budget; `censored` says how many, in which case the speedup is only a bound.
    Keys: speedup, censored_standard, censored_{other}, n_standard, n_{other}."""
    by = {c: [r for r in rows if r["critic"] == c] for c in ("standard", other)}
    if not by["standard"] or not by[other]:
        return {}
    steps = {c: [r["decisions_to_target"] if r["decisions_to_target"] is not None else r["decisions"]
                 for r in rs] for c, rs in by.items()}
    censored = {c: sum(r["decisions_to_target"] is None for r in rs) for c, rs in by.items()}
    all_censored = censored["standard"] == len(by["standard"]) and censored[other] == len(by[other])
    return {"speedup": float("nan") if all_censored else np.mean(steps["standard"]) / np.mean(steps[other]),
            "censored_standard": censored["standard"], f"censored_{other}": censored[other],
            "n_standard": len(by["standard"]), f"n_{other}": len(by[other])}


def workload_of(runs_dir: str) -> str:
    """The workload a runs folder was trained on: runs/{workload}/ -> workload, anything else -> "base"."""
    name = os.path.basename(os.path.normpath(runs_dir))
    return name if name in WORKLOADS else "base"


def summarize(runs_dir: str, cfg: dict, baselines_path: str, smooth: int = 3, rule: str = "stay",
              workload: str | None = None) -> list[dict]:
    """workload: the trace the runs were trained on (for the baselines); default from the folder name."""
    runs = find_runs(runs_dir)
    if not runs:
        raise SystemExit(f"no {{critic}}_c{{C}}_s{{seed}}.csv files in {runs_dir}")
    base = get_baselines(sorted({C for _, C, _, _ in runs}), cfg, baselines_path, workload or workload_of(runs_dir))
    rows = []
    for critic, C, seed, p in runs:
        try:
            rows.append({"critic": critic, "cache_size": C, "seed": seed,
                         **summarize_run(load_run(p), base[C], smooth, rule)})
        except ValueError as e:          # empty CSV or no eval yet (run cut off or still running)
            print(f"skipping {os.path.basename(p)}: {e}")
    if not rows:
        raise SystemExit("no run has an eval yet")
    with open(os.path.join(runs_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows({k: ("" if r[k] is None else r[k]) for k in SUMMARY_COLUMNS} for r in rows)
    _print_summary(rows, base, smooth, rule)
    return rows


def _fmt(x, spec=".3f"):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def _print_summary(rows: list[dict], base: dict[int, dict[str, float]], smooth: int, rule: str) -> None:
    for C in sorted({r["cache_size"] for r in rows}):
        b = base[C]
        print(f"\nC = {C}:  LRU {b['lru']:.3f}  ARC {b['arc']:.3f}  Belady {b['belady']:.3f}  "
              f"target {target_for(b):.3f}   (to target: mean of last {smooth} evals <= target, rule {rule!r})")
        print(f"  {'run':16s} {'final':>6s} {'last3':>6s} {'gap':>6s} {'auc':>6s} {'to target':>10s} "
              f"{'expl_var':>8s} {'grad_var':>9s}")
        rs = [r for r in rows if r["cache_size"] == C]
        for r in rs:
            print(f"  {r['critic'] + ' s' + str(r['seed']):16s} {r['final_eval']:6.3f} {r['last3']:6.3f} "
                  f"{r['gap_closed']:6.2f} {r['auc']:6.3f} {_fmt(r['decisions_to_target'], '10,.0f'):>10s} "
                  f"{r['expl_var_last50']:8.2f} {_fmt(r['grad_var_median'], '9.2e'):>9s}")
        for critic in ARM_ORDER:
            cr = [r for r in rs if r["critic"] == critic]
            if cr:
                m = lambda k: np.mean([r[k] for r in cr])
                print(f"  {critic + ' mean':16s} {m('final_eval'):6.3f} {m('last3'):6.3f} {m('gap_closed'):6.2f} "
                      f"{m('auc'):6.3f} {'reached ' + str(sum(r['decisions_to_target'] is not None for r in cr)) + '/' + str(len(cr)):>10s} "
                      f"{m('expl_var_last50'):8.2f}")
        for other, what in (("privileged", "total"), ("mixed", "baseline only"), ("reverse", "bootstrap only")):
            s = speedup(rs, other)
            if s:
                note = "" if not (s["censored_standard"] or s[f"censored_{other}"]) else (
                    f"  (bound: {s['censored_standard']}/{s['n_standard']} standard and "
                    f"{s[f'censored_{other}']}/{s[f'n_{other}']} {other} runs never reached the target)")
                print(f"  speedup (standard / {other} decisions to target, {what}): "
                      f"{_fmt(s['speedup'], '.2f')}{note}")


# ------------------------------------------------------------------ CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate baselines and trained agents on the fixed eval windows.")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines", help="baseline miss ratios and the target, per cache size")
    b.add_argument("--cache-sizes", type=int, nargs="+", default=None, help="default: cfg total_decisions keys")
    b.add_argument("--out", default="runs/baselines.csv")
    b.add_argument("--workload", choices=list(WORKLOADS), default="base")
    c = sub.add_parser("checkpoint", help="greedy miss ratio of a checkpoint")
    c.add_argument("paths", nargs="+")
    c.add_argument("--episodes", type=int, default=None, help="default: cfg log.eval_episodes")
    x = sub.add_parser("shift", help="train/test shift: trained actors on other cache sizes and workloads")
    x.add_argument("--runs-dir", default="runs")
    x.add_argument("--critics", nargs="+", default=["privileged", "standard"])
    x.add_argument("--train-C", type=int, nargs="+", default=None, help="default: every checkpoint found")
    x.add_argument("--test-C", type=int, nargs="+", default=None, help="default: cfg total_decisions keys")
    x.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed found")
    x.add_argument("--workloads", nargs="+", default=SHIFT_WORKLOADS, choices=list(WORKLOADS))
    x.add_argument("--all-pairs", action="store_true",
                   help="non-base workloads at every test C too (default: only test C = train C)")
    x.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (1 = no pool)")
    x.add_argument("--episodes", type=int, default=None, help="default: cfg log.eval_episodes")
    x.add_argument("--out", default=None, help="default: {runs-dir}/shift.csv")
    s = sub.add_parser("summary", help="per-run and per-cache-size results from train.py CSVs")
    s.add_argument("--runs-dir", default="runs")
    s.add_argument("--baselines", default=None, help="default: {runs-dir}/baselines.csv")
    s.add_argument("--smooth", type=int, default=3, help="evals averaged for steps to target (1 = raw)")
    s.add_argument("--rule", choices=("stay", "first"), default="stay",
                   help="stay: reach the target and stay there (default); first: first time it gets there")
    s.add_argument("--workload", choices=list(WORKLOADS), default=None,
                   help="trace the runs were trained on; default: the folder name if it is a workload, else base")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "baselines":
        sizes = args.cache_sizes or sorted(cfg["total_decisions"])
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        res = {C: baseline_miss_ratios(get_trace(cfg, C, args.workload), C, cfg) for C in sizes}
        write_baselines(args.out, res, cfg)
        for C, r in res.items():
            print(f"C={C}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()) + f"  target {target_for(r):.3f}")
        print(f"wrote {args.out}")
    elif args.cmd == "checkpoint":
        for p in args.paths:
            print(f"{p}: {evaluate_checkpoint(p, n_episodes=args.episodes):.4f}")
    elif args.cmd == "shift":
        run_shift(cfg, args.runs_dir, args.critics, args.workloads, args.test_C or sorted(cfg["total_decisions"]),
                  args.train_C, args.seeds, args.all_pairs, args.workers, args.episodes, args.out)
    else:
        summarize(args.runs_dir, cfg, args.baselines or os.path.join(args.runs_dir, "baselines.csv"), args.smooth,
                  args.rule, args.workload)


if __name__ == "__main__":
    main()
