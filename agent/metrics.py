"""Gradient variance and critic explained variance.

    explained_variance(values, returns) -> float     how well the critic predicts its targets
    gradient_variance(agent, n_batches, batch_size)  how noisy the actor's policy gradient is (H1)

scripts/train.py imports both and logs them every update (explained_var) and every
`gradvar_every` updates (grad_var). Call them after agent.update(), when agent.buffer holds the
rollout's values, returns and advantages.
"""
import torch

from agent.ppo import PPOAgent


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """1 - Var(returns - values) / Var(returns), over all elements (any shape, e.g. [T, N]).

    1 = the critic predicts every return exactly; 0 = no better than predicting the mean return;
    < 0 = worse than the mean (its errors are larger than the returns' own spread).
    nan if Var(returns) == 0 (nothing to explain).
    """
    v, r = values.detach().flatten().double(), returns.detach().flatten().double()
    var_r = r.var(correction=0).item()
    return float("nan") if var_r == 0 else 1 - (r - v).var(correction=0).item() / var_r


def gradient_variance(agent: PPOAgent, n_batches: int = 16, batch_size: int = 2048) -> float:
    """Total variance of the policy-gradient estimate over random minibatches of the current rollout.

    Draws n_batches minibatches (each without replacement, size min(batch_size, rollout size)),
    takes agent.policy_gradient(batch) for each (flat gradient of -(advantage * logp).mean() w.r.t.
    the actor's parameters, raw advantages), and returns the sum over parameters of the per-parameter
    variance across batches, i.e. the trace of the gradient covariance. Changes no weights.

    Note: raw advantages, so the number also scales with the advantages' size and depends on the
    current policy; compare runs at matched points (same update index, same batch_size).
    """
    if n_batches < 2:
        raise ValueError(f"n_batches must be >= 2 to estimate a variance, got {n_batches}")
    size = min(batch_size, agent.buffer.n_steps * agent.buffer.n_envs)
    grads = torch.stack([agent.policy_gradient(agent.buffer.sample(size)) for _ in range(n_batches)])
    return float(grads.var(dim=0, correction=0).sum().item())
