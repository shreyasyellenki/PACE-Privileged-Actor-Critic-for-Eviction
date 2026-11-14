"""T0: the config and the interfaces that every other agent task codes against."""
import inspect

import pytest

from agent import networks, ppo
from agent.config import REQUIRED_KEYS, validate_config


def test_config_has_every_required_key(cfg):
    for section, keys in REQUIRED_KEYS.items():
        d = cfg[section] if section else cfg
        for k in keys:
            assert k in d, f"missing {section}.{k}"


def test_config_budget_covers_project_cache_sizes(cfg):
    assert set(cfg["total_decisions"]) >= {64, 256, 1024}
    assert all(v > 0 for v in cfg["total_decisions"].values())


def test_config_rollout_divisible_by_envs(cfg):
    assert cfg["ppo"]["rollout_decisions"] % cfg["n_envs"] == 0


def test_validate_config_rejects_missing_key(cfg):
    bad = {**cfg, "ppo": {k: v for k, v in cfg["ppo"].items() if k != "clip"}}
    with pytest.raises(KeyError, match="ppo.clip"):
        validate_config(bad)


def test_small_cfg_is_valid(small_cfg):
    validate_config(small_cfg)


def _params(fn) -> list[str]:
    return [p for p in inspect.signature(fn).parameters if p != "self"]


@pytest.mark.parametrize("obj, params", [
    (networks.mlp, ["sizes", "activation", "out_gain"]),
    (networks.SlotEncoder.__init__, ["in_dim", "hidden"]),
    (networks.Actor.__init__, ["hidden"]),
    (networks.Actor.forward, ["actor_obs"]),
    (networks.Critic.__init__, ["hidden"]),
    (networks.Critic.forward, ["actor_obs", "priv_obs"]),
    (networks.make_critic, ["name", "hidden"]),
    (ppo.RolloutBuffer.__init__, ["n_steps", "n_envs", "cache_size", "store_priv", "device"]),
    (ppo.RolloutBuffer.add, ["t", "actor", "priv", "action", "logp", "value", "reward", "discount",
                             "trunc", "next_value"]),
    (ppo.RolloutBuffer.minibatches, ["size", "generator"]),
    (ppo.RolloutBuffer.sample, ["size", "generator"]),
    (ppo.compute_advantages, ["buf", "lam", "reward_scale"]),
    (ppo.PPOAgent.__init__, ["cache_size", "critic_name", "cfg", "device", "gamma"]),
    (ppo.PPOAgent.collect_rollout, ["venv", "obs"]),
    (ppo.PPOAgent.policy_gradient, ["batch"]),
    (ppo.PPOAgent.critic_inputs, ["batch"]),
])
def test_signatures(obj, params):
    assert _params(obj) == params


@pytest.mark.parametrize("name", ["act", "value", "obs_to_tensors", "update", "as_policy",
                                  "state_dict", "load_state_dict"])
def test_agent_has_method(name):
    assert callable(getattr(ppo.PPOAgent, name))


def test_critic_registry():
    assert "standard" in networks.CRITICS
    for name, cls in networks.CRITICS.items():
        assert issubclass(cls, networks.Critic), name
        assert isinstance(cls.uses_priv, bool), name
    assert networks.StandardCritic.uses_priv is False


def test_make_critic_rejects_unknown_name():
    with pytest.raises(ValueError, match="standard"):
        networks.make_critic("nope")
