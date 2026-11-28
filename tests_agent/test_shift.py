"""Train/test shift: named workloads, loading an actor at another cache size, shift jobs and rows."""
import csv

import numpy as np
import pytest

from scripts import evaluate as ev
from scripts.train import train
from sim.policies import evaluate
from sim.traces import WORKLOADS, generate, make_trace, trace_path

C = 8


def test_trace_path_keeps_base_name_and_names_workloads():
    assert trace_path(64) == trace_path(64, workload="base") == "data/trace_c64_s0.npz"   # existing files
    assert trace_path(64, workload="scan_heavy") == "data/trace_scan_heavy_c64_s0.npz"
    with pytest.raises(ValueError):
        trace_path(64, workload="nope")


def test_base_workload_unchanged_and_others_differ():
    base = make_trace(5_000, C, seed=0)
    assert np.array_equal(base.reqs, generate(5_000, C, 0))          # same trace as before workloads existed
    assert base.seed == 0
    for w in WORKLOADS:
        if w != "base":
            assert not np.array_equal(make_trace(5_000, C, seed=0, workload=w).reqs, base.reqs), w
    assert make_trace(5_000, C, seed=0, workload="base_s1").seed == 1


def test_shift_jobs_rule():
    ckpts = [("privileged", 64, 0, "a.pt"), ("privileged", 256, 0, "b.pt")]
    jobs = ev.shift_jobs(ckpts, ["base", "scan_heavy"], [64, 256])
    pairs = {(j[1], j[4], j[5]) for j in jobs}
    assert pairs == {(64, "base", 64), (64, "base", 256), (256, "base", 64), (256, "base", 256),
                     (64, "scan_heavy", 64), (256, "scan_heavy", 256)}
    assert len(ev.shift_jobs(ckpts, ["base", "scan_heavy"], [64, 256], all_pairs=True)) == 8


@pytest.fixture
def ckpt(small_cfg, tiny_trace, tmp_path):
    csv_path = train(small_cfg, "privileged", C, 0, out_dir=str(tmp_path), trace=tiny_trace,
                     total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    return csv_path.replace(".csv", ".pt")


def test_load_actor_at_another_cache_size(ckpt, small_cfg):
    agent, _ = ev.load_actor(ckpt, 2 * C)
    assert agent.cache_size == 2 * C
    trace = make_trace(20_000, 2 * C, seed=0)
    mr = evaluate(trace, 2 * C, agent.as_policy(), **ev.eval_kwargs(small_cfg))
    assert 0.0 <= mr <= 1.0


def test_shift_row_without_shift_matches_checkpoint_eval(ckpt, small_cfg, tiny_trace):
    refs = ev.shift_baselines(tiny_trace, C, small_cfg)
    row = ev.shift_row(("privileged", C, 0, ckpt, "base", C), tiny_trace, refs, small_cfg)
    assert row["shifted"] == 0
    assert row["miss_ratio"] == pytest.approx(ev.evaluate_checkpoint(ckpt, trace=tiny_trace))
    assert row["gap_closed"] == pytest.approx((refs["lru"] - row["miss_ratio"]) / (refs["lru"] - refs["belady"]))
    assert set(row) == set(ev.SHIFT_COLUMNS)


def test_run_shift_end_to_end(ckpt, small_cfg, tiny_trace, tmp_path, monkeypatch):
    """Inline (workers=1), with the trace lookup pointed at the tiny trace."""
    traces = {("base", C): tiny_trace, ("hot_heavy", C): make_trace(20_000, C, seed=0, workload="hot_heavy")}
    monkeypatch.setattr(ev, "get_trace", lambda cfg, c, w="base": traces[(w, c)])
    ev._WORKER_TRACES.clear()
    rows = ev.run_shift(small_cfg, str(tmp_path), ["privileged"], ["base", "hot_heavy"], [C])
    ev._WORKER_TRACES.clear()
    assert sorted(r["workload"] for r in rows) == ["base", "hot_heavy"]
    with open(tmp_path / "shift.csv") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert (tmp_path / "shift_baselines.csv").exists()
