"""Load and validate config.yaml.

Usage:
    cfg = load_config()                       # dict; cfg["ppo"]["clip"], cfg["total_decisions"][64], ...
"""
import yaml

REQUIRED_KEYS = {
    "": ("trace_len", "episode_len", "n_envs", "total_decisions", "model", "ppo", "log"),
    "model": ("hidden",),
    "ppo": ("rollout_decisions", "epochs", "minibatch", "clip", "lam", "actor_lr", "critic_lr",
            "value_norm", "value_norm_rate", "entropy_coef", "max_grad_norm"),
    "log": ("eval_every", "eval_episodes", "gradvar_every", "gradvar_batches", "gradvar_batch_size",
            "checkpoint_every"),
}


def load_config(path: str = "config.yaml") -> dict:
    """Read the YAML config and check that every required key is present."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Raise KeyError naming the first missing key; ValueError if rollout_decisions % n_envs != 0."""
    for section, keys in REQUIRED_KEYS.items():
        d = cfg[section] if section else cfg
        for k in keys:
            if k not in d:
                raise KeyError(f"config is missing {section + '.' if section else ''}{k}")
    if cfg["ppo"]["rollout_decisions"] % cfg["n_envs"]:
        raise ValueError("ppo.rollout_decisions must be a multiple of n_envs")
