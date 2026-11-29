"""Predictability experiment: preview-burst traces, training on a workload, summary and plots."""
import os

import numpy as np
import pytest

from scripts import evaluate as ev
from scripts.train import default_out_dir, train
from sim.traces import generate, make_trace

C = 8
PHASE = 100 * C
N = 40 * PHASE


def preview_positions(seed=0):
    """Same seed, p = 0 vs p = 1: the traces differ exactly at the preview requests."""
    a, b = generate(N, C, seed, preview_p=0.0), generate(N, C, seed, preview_p=1.0)
    return a, b, np.flatnonzero(a != b)


def next_phase_count(x, t):
    ph = t // PHASE
    return int((x[(ph + 1) * PHASE:(ph + 2) * PHASE] == x[t]).sum())


def test_no_preview_leaves_trace_unchanged():
    assert np.array_equal(generate(20_000, C, 3), generate(20_000, C, 3, preview_p=None))


def test_preview_only_in_window_and_matched_across_p():
    a, b, pos = preview_positions()
    assert len(pos) > 0
    assert np.all(pos % PHASE >= PHASE - 10 * C)                 # only in the last 10C requests of a phase
    assert len(pos) == pytest.approx(0.3 * 10 * C * (N // PHASE), rel=0.25)   # preview_rate of the window
    c = generate(N, C, 0, preview_p=0.5)
    assert np.array_equal(np.flatnonzero((c != a) & (c != b)), [])   # p only changes WHICH set is previewed


def test_real_previews_become_hot_and_decoys_do_not():
    a, b, pos = preview_positions()
    pos = pos[pos < N - 2 * PHASE]
    real = np.median([next_phase_count(b, t) for t in pos])
    decoy = np.median([next_phase_count(a, t) for t in pos])
    assert real > 10 * max(decoy, 1)


def test_half_the_phases_are_real_at_p05():
    a, _, pos = preview_positions()
    c = generate(N, C, 0, preview_p=0.5)
    phases = np.unique(pos // PHASE)
    real = [np.any(c[pos[pos // PHASE == ph]] != a[pos[pos // PHASE == ph]]) for ph in phases]
    assert 0.2 < np.mean(real) < 0.8


def test_bad_preview_args():
    with pytest.raises(ValueError):
        generate(1000, C, 0, preview_p=1.5)
    with pytest.raises(ValueError):
        generate(1000, C, 0, preview_p=0.5, preview_mult=100)    # window as long as the phase


def test_default_out_dir_and_workload_folder():
    assert default_out_dir() == "runs"
    assert default_out_dir("pred_p1") == os.path.join("runs", "pred_p1")
    assert ev.workload_of("runs/pred_p05") == "pred_p05" and ev.workload_of("runs") == "base"


def test_train_on_workload_records_it(small_cfg, tmp_path):
    trace = make_trace(20_000, C, seed=0, workload="pred_p1")
    csv_path = train(small_cfg, "privileged", C, 0, out_dir=str(tmp_path), trace=trace, workload="pred_p1",
                     total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    import torch
    assert torch.load(csv_path.replace(".csv", ".pt"), weights_only=False)["workload"] == "pred_p1"
    last = ev.load_run(csv_path)["eval_miss_ratio"][-1]
    assert ev.evaluate_checkpoint(csv_path.replace(".csv", ".pt"), trace=trace) == pytest.approx(last)


def test_summary_and_plots_end_to_end(small_cfg, tmp_path, monkeypatch):
    """Train tiny runs into runs/pred_p0 and runs/pred_p1, then plot_pred summarizes and plots them."""
    from scripts import plot_pred
    traces = {w: make_trace(20_000, C, seed=0, workload=w) for w in ("pred_p0", "pred_p1")}
    monkeypatch.setattr(ev, "get_trace", lambda cfg, c, w="base": traces[w])
    arms = {"pred_p0": ("standard", "privileged"), "pred_p1": ("standard", "privileged", "mixed")}  # mixed only at p1
    for w in traces:
        for critic in arms[w]:
            train(small_cfg, critic, C, 0, out_dir=str(tmp_path / w), trace=traces[w], workload=w,
                  total_decisions=2 * small_cfg["ppo"]["rollout_decisions"])
    rows, base = plot_pred.collect(str(tmp_path), small_cfg)
    assert list(rows) == ["pred_p0", "pred_p1"]                         # ordered by preview_p
    assert len(rows["pred_p0"]) == 2 and len(rows["pred_p1"]) == 3
    assert plot_pred.arms_in(rows) == ["standard", "privileged", "mixed"]
    assert (tmp_path / "pred_p1" / "summary.csv").exists() and C in base["pred_p0"]
    plot_pred.write_pred_summary(str(tmp_path / "pred_summary.csv"), rows)
    assert len((tmp_path / "pred_summary.csv").read_text().splitlines()) == 6
    plot_pred.save(plot_pred.plot_effect(rows), str(tmp_path), "pred_effect", ["png"])
    plot_pred.save(plot_pred.plot_curves(str(tmp_path), base, list(rows)), str(tmp_path), "curves", ["png"])
    assert (tmp_path / "pred_effect.png").exists() and (tmp_path / "curves.png").exists()
