"""T5: scripts/train.py writes the CSV and checkpoint, is deterministic per seed, and has a sane CLI."""
import copy
import csv
import os

import pytest
import torch

from agent.ppo import ARMS, PPOAgent, RolloutBuffer
from scripts import train as train_mod
from scripts.train import COLUMNS, bootstrap_weight, build_parser, main, train

C = 8
HEADER = ["update", "decisions", "requests", "wall_time", "policy_loss", "value_loss", "entropy", "kl",
          "clipfrac", "explained_var", "bootstrap_weight", "rollout_miss_ratio", "train_miss_ratio",
          "eval_miss_ratio", "grad_var", "value_loss_boot", "explained_var_boot"]


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def run(cfg, trace, out_dir, seed=0, n_rollouts=3):
    return train(cfg, "standard", C, seed, out_dir=str(out_dir), trace=trace,
                 total_decisions=n_rollouts * cfg["ppo"]["rollout_decisions"])


def test_smoke_csv_and_checkpoint(small_cfg, tiny_trace, tmp_path):
    path = run(small_cfg, tiny_trace, tmp_path)
    assert path == os.path.join(str(tmp_path), "standard_c8_s0.csv")
    header, rows = read_csv(path)
    assert header == HEADER == list(COLUMNS)
    assert len(rows) == 3
    recs = [dict(zip(header, r)) for r in rows]
    per = small_cfg["ppo"]["rollout_decisions"]
    requests = [int(r["requests"]) for r in recs]
    for u, r in enumerate(recs, 1):
        assert int(r["update"]) == u and int(r["decisions"]) == per * u
        assert r["eval_miss_ratio"] != "" and 0 <= float(r["eval_miss_ratio"]) <= 1
        assert r["grad_var"] != "" and float(r["grad_var"]) > 0
        assert 0 < float(r["bootstrap_weight"]) <= 1
        assert 0 < float(r["rollout_miss_ratio"]) <= 1
    assert requests[0] > 0 and all(b > a for a, b in zip(requests, requests[1:]))
    assert float(recs[0]["rollout_miss_ratio"]) == pytest.approx(per / requests[0])

    ckpt = torch.load(os.path.join(str(tmp_path), "standard_c8_s0.pt"), weights_only=False)
    assert ckpt["update"] == 3 and ckpt["seed"] == 0 and ckpt["decisions"] == 3 * per
    PPOAgent(C, "standard", small_cfg).load_state_dict(ckpt["agent"])


def test_same_seed_same_rows(small_cfg, tiny_trace, tmp_path):
    def rows(seed, sub):
        _, rs = read_csv(run(small_cfg, tiny_trace, tmp_path / sub, seed=seed, n_rollouts=2))
        return [r[:3] + r[4:] for r in rs]   # drop wall_time
    a, b, c = rows(0, "a"), rows(0, "b"), rows(1, "c")
    assert a == b
    assert a != c


def test_cli_rejects_unknown_critic():
    with pytest.raises(SystemExit):
        main(["--critic", "nope", "--cache-size", str(C)])
    critic_action = next(a for a in build_parser()._actions if a.dest == "critic")
    assert list(critic_action.choices) == sorted(ARMS)


def test_missing_trace_is_generated(small_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = copy.deepcopy(small_cfg)
    cfg["trace_len"] = 20_000
    train(cfg, "standard", C, 0, out_dir="runs", total_decisions=cfg["ppo"]["rollout_decisions"])
    assert (tmp_path / "data" / "trace_c8_s0.npz").exists()
    assert (tmp_path / "runs" / "standard_c8_s0.csv").exists()


def test_bootstrap_weight_hand_built():
    buf = RolloutBuffer(3, 1, C, store_priv=False)
    buf.discount.fill_(0.5)
    # w_2 = 0.5, w_1 = 0.25, w_0 = 0.125
    assert bootstrap_weight(buf) == pytest.approx((0.125 + 0.25 + 0.5) / 3)
    buf.trunc[0, 0] = True
    # w_0 restarts at the truncation: 0.5
    assert bootstrap_weight(buf) == pytest.approx((0.5 + 0.25 + 0.5) / 3)


def test_local_metric_fallbacks():
    v = torch.tensor([1.0, 2.0, 3.0])
    assert train_mod.explained_variance(v, v) == pytest.approx(1.0)
    assert train_mod.explained_variance(torch.zeros(3), v) == pytest.approx(0.0)
    assert train_mod.explained_variance(v, torch.ones(3)) != train_mod.explained_variance(v, torch.ones(3))  # nan
