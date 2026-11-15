"""Shared fixtures for agent tests. Run: python -m pytest tests_agent  (add -m "not slow" to skip slow)."""
import copy

import numpy as np
import pytest
import torch

from agent.config import load_config
from sim.cache_env import ACTOR_DIM, PRIV_DIM
from sim.traces import make_trace

C = 8   # tiny cache for fast tests
B = 4   # fake batch size


@pytest.fixture(scope="session")
def cfg() -> dict:
    """The real config.yaml."""
    return load_config("config.yaml")


@pytest.fixture
def small_cfg(cfg) -> dict:
    """Config shrunk for fast tests: 4 envs x 16 steps per rollout, tiny episodes."""
    c = copy.deepcopy(cfg)
    c["episode_len"] = 400
    c["n_envs"] = 4
    c["total_decisions"] = {C: 4 * 16 * 3}
    c["model"]["hidden"] = 16
    c["ppo"].update(rollout_decisions=4 * 16, minibatch=16, epochs=2)
    c["log"].update(eval_every=1, eval_episodes=2, gradvar_every=1, gradvar_batches=4,
                    gradvar_batch_size=16, checkpoint_every=1)
    return c


@pytest.fixture(scope="session")
def tiny_trace():
    """Synthetic trace for C = 8 (20k requests: 16k train, 4k eval)."""
    return make_trace(20_000, C, seed=0)


@pytest.fixture
def fake_obs():
    """Random obs batch shaped and scaled like env output: {"actor": [B, C, ACTOR_DIM] in [0, 1.5],
    "priv": [B, C, PRIV_DIM] in [0, 1]}."""
    g = torch.Generator().manual_seed(0)
    return {"actor": torch.rand(B, C, ACTOR_DIM, generator=g) * 1.5,
            "priv": torch.rand(B, C, PRIV_DIM, generator=g)}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)
