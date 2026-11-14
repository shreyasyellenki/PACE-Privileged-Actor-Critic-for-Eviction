"""Actor and critic networks. Every network treats the C cache slots as a SET.

Each slot's features go through the same MLP (shared weights), then the slots are pooled (mean and
max). Reordering the slots therefore reorders the actor's logits the same way and leaves every
critic's value unchanged (the env promises slot order means nothing).

Shapes (B = batch, C = cache size):
    actor_obs: [B, C, ACTOR_DIM]   past features    (obs["actor"])
    priv_obs:  [B, C, PRIV_DIM]    future features  (obs["priv"]; privileged critics only)
    Actor(actor_obs)               -> logits [B, C]   (one score per slot; softmax = eviction probs)
    critic(actor_obs, priv_obs)    -> value  [B]

Adding a critic (e.g. the privileged one):
    class PrivilegedCritic(Critic):
        uses_priv = True
        def __init__(self, hidden): ...                 # same hidden size as StandardCritic
        def forward(self, actor_obs, priv_obs): ...     # concat(actor, priv) per slot
    CRITICS["privileged"] = PrivilegedCritic
Training code, buffer, and tests then pick it up with no other changes.
"""
from typing import ClassVar, Sequence

import torch
import torch.nn as nn

from sim.cache_env import ACTOR_DIM, PRIV_DIM  # noqa: F401  (PRIV_DIM: for privileged critics)


def mlp(sizes: Sequence[int], activation: type[nn.Module] = nn.ReLU, out_gain: float = 1.0) -> nn.Sequential:
    """MLP with layer sizes [in, h1, ..., out]; activation between layers, none after the last.
    Orthogonal init (gain sqrt(2) on hidden layers, `out_gain` on the last layer), zero biases."""
    raise NotImplementedError


class SlotEncoder(nn.Module):
    """Per-slot MLP + pooling over slots.

    forward(x [B, C, in_dim]) -> (slot_emb [B, C, hidden], pooled [B, 2 * hidden])
        pooled = concat(mean over slots, max over slots)
    """

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.in_dim, self.hidden = in_dim, hidden
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Actor(nn.Module):
    """Eviction policy. Sees ONLY actor_obs (past features), so it is deployable.

    logit for slot i = head(concat(slot_emb_i, pooled)); the head's last layer uses gain 0.01 so the
    initial policy is close to uniform over slots.
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        raise NotImplementedError

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """actor_obs [B, C, ACTOR_DIM] -> logits [B, C]."""
        raise NotImplementedError

    def dist(self, actor_obs: torch.Tensor) -> torch.distributions.Categorical:
        """Categorical over slots."""
        return torch.distributions.Categorical(logits=self(actor_obs))


class Critic(nn.Module):
    """Base class every critic follows.

    uses_priv: if True, the trainer passes priv_obs; if False it passes None.
    Constructor takes only `hidden`, so all critics are built the same way and stay the same size.
    Values are in SCALED return units (see agent.ppo: return * (1 - gamma)).
    """

    uses_priv: ClassVar[bool] = False

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.hidden = hidden

    def forward(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        """-> value [B]."""
        raise NotImplementedError


class StandardCritic(Critic):
    """V(s) from past features only: SlotEncoder(ACTOR_DIM) -> pooled -> MLP -> scalar."""

    uses_priv = False

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        raise NotImplementedError

    def forward(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


CRITICS: dict[str, type[Critic]] = {"standard": StandardCritic}


def make_critic(name: str, hidden: int = 64) -> Critic:
    """Build a registered critic by name. Raises ValueError listing valid names."""
    if name not in CRITICS:
        raise ValueError(f"unknown critic {name!r}; choose from {sorted(CRITICS)}")
    return CRITICS[name](hidden)
