"""scripts/evaluate.py: baselines, checkpoint eval, steps to target, run summaries."""
import math

import numpy as np
import pytest

from scripts import evaluate as ev
from scripts.train import train
from sim.policies import POLICIES, evaluate

C = 8


def fake_run(evals, every=10, per=1000):
    """A train.py-like run dict with an eval every `every` updates."""
    n = every * len(evals)
    mr = np.full(n, np.nan)
    mr[every - 1::every] = evals
    u = np.arange(1, n + 1, dtype=float)
    return {"update": u, "decisions": u * per, "requests": u * per * 2, "eval_miss_ratio": mr,
            "explained_var": np.zeros(n), "grad_var": np.full(n, np.nan)}


def test_steps_to_target_raw_and_smoothed():
    run = fake_run([0.60, 0.48, 0.60, 0.49, 0.48, 0.47])      # target 0.495; evals at 10k..60k decisions
    assert ev.steps_to_target(run, 0.495, smooth=1, rule="first") == (20_000, 40_000)   # the lucky 2nd eval
    assert ev.steps_to_target(run, 0.495, smooth=1, rule="stay") == (40_000, 80_000)    # below from the 4th on
    assert ev.steps_to_target(run, 0.495, smooth=3) == (60_000, 120_000)                # mean(0.49, 0.48, 0.47)
    assert ev.steps_to_target(fake_run([0.6, 0.6, 0.6]), 0.495) is None
    with pytest.raises(ValueError):
        ev.steps_to_target(run, 0.495, smooth=0)
    with pytest.raises(ValueError):
        ev.steps_to_target(run, 0.495, rule="nope")


def test_early_dip_that_does_not_last_only_counts_for_rule_first():
    """Seen in a real run: below target for 3 evals early, then worse than LRU for the rest."""
    run = fake_run([0.48, 0.48, 0.48, 0.60, 0.60, 0.60])
    assert ev.steps_to_target(run, 0.495, rule="first") == (30_000, 60_000)
    assert ev.steps_to_target(run, 0.495, rule="stay") is None


def test_summarize_run_gap_closed_and_auc():
    base = {"lru": 0.6, "arc": 0.4, "belady": 0.4}               # target 0.5
    s = ev.summarize_run(fake_run([0.6, 0.55, 0.5, 0.5, 0.5]), base)
    assert s["last3"] == pytest.approx(0.5) and s["gap_closed"] == pytest.approx(0.5)
    assert s["auc"] == pytest.approx(np.mean([0.6, 0.55, 0.5, 0.5, 0.5]))
    assert s["decisions_to_target"] == 50_000 and s["final_eval"] == pytest.approx(0.5)


def test_speedup_and_censoring():
    def row(critic, steps, budget=1000):
        return {"critic": critic, "decisions_to_target": steps, "decisions": budget}
    assert ev.speedup([row("standard", 200), row("standard", 400),
                       row("privileged", 100), row("privileged", 200)])["speedup"] == pytest.approx(2.0)
    s = ev.speedup([row("standard", None), row("privileged", 500)])      # unreached = full budget
    assert s["speedup"] == pytest.approx(2.0) and s["censored_standard"] == 1
    assert math.isnan(ev.speedup([row("standard", None), row("privileged", None)])["speedup"])
    assert ev.speedup([row("standard", 100)]) == {}


def test_baselines_round_trip_and_ordering(small_cfg, tiny_trace, tmp_path):
    res = ev.baseline_miss_ratios(tiny_trace, C, small_cfg)
    assert set(res) == set(POLICIES)
    assert res["belady"] <= min(res.values()) + 1e-12
    path = str(tmp_path / "baselines.csv")
    ev.write_baselines(path, {C: res}, small_cfg)
    assert ev.read_baselines(path) == {C: pytest.approx(res)}
    assert ev.get_baselines([C], small_cfg, path) == {C: pytest.approx(res)}   # reused, not recomputed


def test_checkpoint_eval_matches_training_eval(small_cfg, tiny_trace, tmp_path):
    """Same windows and settings as train.py: the checkpoint's miss ratio equals the CSV's last eval."""
    csv_path = train(small_cfg, "privileged", C, 0, out_dir=str(tmp_path), trace=tiny_trace,
                     total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    last = ev.load_run(csv_path)["eval_miss_ratio"][-1]
    agent, _ = ev.load_agent(csv_path.replace(".csv", ".pt"))
    assert agent.critic_name == "privileged" and agent.cache_size == C
    assert ev.evaluate_checkpoint(csv_path.replace(".csv", ".pt"), trace=tiny_trace) == pytest.approx(last)
    assert last == pytest.approx(evaluate(tiny_trace, C, agent.as_policy(), **ev.eval_kwargs(small_cfg)))


def test_summary_end_to_end(small_cfg, tiny_trace, tmp_path):
    for critic in ("standard", "privileged"):
        train(small_cfg, critic, C, 0, out_dir=str(tmp_path), trace=tiny_trace,
              total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    base_path = str(tmp_path / "baselines.csv")
    ev.write_baselines(base_path, {C: ev.baseline_miss_ratios(tiny_trace, C, small_cfg)}, small_cfg)
    (tmp_path / "notes.csv").write_text("not a run\n")              # ignored: wrong name pattern
    (tmp_path / "standard_c8_s1.csv").write_text("update,decisions,eval_miss_ratio\n")   # cut off: skipped
    rows = ev.summarize(str(tmp_path), small_cfg, base_path)
    assert sorted((r["critic"], r["seed"]) for r in rows) == [("privileged", 0), ("standard", 0)]
    assert (tmp_path / "summary.csv").exists()
    header = (tmp_path / "summary.csv").read_text().splitlines()[0].split(",")
    assert header == list(ev.SUMMARY_COLUMNS)
