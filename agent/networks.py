"""Actor and critic networks. Every network treats the C cache slots as a SET.

Each slot's features go through the same MLP (shared weights), then the slots are pooled (mean and
max). Reordering the slots therefore reorders the actor's logits the same way and leaves every
critic's value unchanged (the env promises slot order means nothing).

Shapes (B = batch, C = cache size):
    actor_obs: [B, C, ACTOR_DIM]   past features    (obs["actor"])
    priv_obs:  [B, C, PRIV_DIM]    future features  (obs["priv"]; privileged critics only)
    Actor(actor_obs)               -> logits [B, C]   (one score per slot; softmax = eviction probs)
    critic(actor_obs, priv_obs)    -> value  [B]

Critics (CRITICS registry):
    "standard"   StandardCritic    past only           SlotEncoder(ACTOR_DIM)
    "privileged" PrivilegedCritic  past + future       SlotEncoder(ACTOR_DIM + PRIV_DIM) on concat(actor, priv)
Both have the same hidden size and head, so the only difference is the input.

Adding another critic:
    class MyCritic(Critic):
        uses_priv = True                                # or False
        def __init__(self, hidden): ...                 # same hidden size as StandardCritic
        def forward(self, actor_obs, priv_obs): ...
    CRITICS["mine"] = MyCritic
Training code, buffer, and tests then pick it up with no other changes.
"""
from typing import ClassVar, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.cache_env import ACTOR_DIM, PRIV_DIM


def mlp(sizes: Sequence[int], activation: type[nn.Module] = nn.ReLU, out_gain: float = 1.0) -> nn.Sequential:
    """MLP with layer sizes [in, h1, ..., out]; activation between layers, none after the last.
    Orthogonal init (gain sqrt(2) on hidden layers, `out_gain` on the last layer), zero biases."""
    layers: list[nn.Module] = []
    n = len(sizes) - 1
    for i in range(n):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.orthogonal_(lin.weight, gain=out_gain if i == n - 1 else 2 ** 0.5)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < n - 1:
            layers.append(activation())
    return nn.Sequential(*layers)


class SlotEncoder(nn.Module):
    """Per-slot MLP + pooling over slots.

    forward(x [B, C, in_dim]) -> (slot_emb [B, C, hidden], pooled [B, 2 * hidden])
        pooled = concat(mean over slots, max over slots)
    """

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.in_dim, self.hidden = in_dim, hidden
        self.net = nn.Sequential(mlp([in_dim, hidden, hidden]), nn.ReLU())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.net(x)
        return emb, torch.cat([emb.mean(dim=-2), emb.amax(dim=-2)], dim=-1)


class Actor(nn.Module):
    """Eviction policy. Sees ONLY actor_obs (past features), so it is deployable.

    logit for slot i = head(concat(slot_emb_i, pooled)); the head's last layer uses gain 0.01 so the
    initial policy is close to uniform over slots.
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.encoder = SlotEncoder(ACTOR_DIM, hidden)
        self.head = mlp([3 * hidden, hidden, 1], out_gain=0.01)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """actor_obs [B, C, ACTOR_DIM] -> logits [B, C]."""
        emb, pooled = self.encoder(actor_obs)
        # head[0] acts on concat(emb, pooled); its pooled half is computed once per batch row, not per slot
        first, h = self.head[0], emb.shape[-1]
        z = F.linear(emb, first.weight[:, :h], first.bias) + F.linear(pooled, first.weight[:, h:]).unsqueeze(-2)
        return self.head[2:](self.head[1](z)).squeeze(-1)

    def dist(self, actor_obs: torch.Tensor) -> torch.distributions.Categorical:
        """Categorical over slots."""
        return torch.distributions.Categorical(logits=self(actor_obs))


class Critic(nn.Module):
    """Base class every critic follows.

    uses_priv: if True, the trainer passes priv_obs; if False it passes None.
    Constructor takes only `hidden`, so all critics are built the same way and stay the same size.
    Values are in SCALED return units (see agent.ppo: return * (1 - gamma)), or, with
    ppo.value_norm, in NORMALIZED units z = (value - mean) / std (agent.ppo converts them back).
    """

    uses_priv: ClassVar[bool] = False

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.hidden = hidden

    def forward(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        """-> value [B]."""
        raise NotImplementedError

    def output_layer(self) -> nn.Linear:
        """The final Linear layer that produces the value. Value normalization (agent.ppo) rescales it
        so the critic's outputs stay the same when the normalization statistics change. Default:
        the last module of self.head; override if a critic is built differently."""
        layer = getattr(self, "head", None)
        layer = layer[-1] if isinstance(layer, nn.Sequential) else None
        if not isinstance(layer, nn.Linear) or layer.out_features != 1:
            raise TypeError(f"{type(self).__name__} must end in self.head[-1] = Linear(..., 1) "
                            "or override output_layer()")
        return layer


class StandardCritic(Critic):
    """V(s) from past features only: SlotEncoder(ACTOR_DIM) -> pooled -> MLP -> scalar."""

    uses_priv = False

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        self.encoder = SlotEncoder(ACTOR_DIM, hidden)
        self.head = mlp([2 * hidden, hidden, 1], out_gain=1.0)

    def forward(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encoder(actor_obs)[1]).squeeze(-1)


class PrivilegedCritic(Critic):
    """V(s, future) from past AND future features: SlotEncoder(ACTOR_DIM + PRIV_DIM) on
    concat(actor, priv) per slot -> pooled -> MLP -> scalar.

    Identical to StandardCritic except for the encoder's input width, so the ONLY difference between
    the two critics is what they see (PRIV_DIM * hidden extra weights in the first layer).
    Only this critic sees priv; the actor is a separate network and never does.
    """

    uses_priv = True

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        self.encoder = SlotEncoder(ACTOR_DIM + PRIV_DIM, hidden)
        self.head = mlp([2 * hidden, hidden, 1], out_gain=1.0)

    def forward(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        if priv_obs is None:
            raise ValueError("PrivilegedCritic needs priv_obs [B, C, PRIV_DIM]; got None")
        x = torch.cat([actor_obs, priv_obs], dim=-1)          # [B, C, ACTOR_DIM + PRIV_DIM]
        return self.head(self.encoder(x)[1]).squeeze(-1)


CRITICS: dict[str, type[Critic]] = {"standard": StandardCritic, "privileged": PrivilegedCritic}


def make_critic(name: str, hidden: int = 64) -> Critic:
    """Build a registered critic by name. Raises ValueError listing valid names."""
    if name not in CRITICS:
        raise ValueError(f"unknown critic {name!r}; choose from {sorted(CRITICS)}")
    return CRITICS[name](hidden)
