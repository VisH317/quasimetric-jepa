"""
wm_cost.py — GoalConditionedCost: the `Costable` wrapper that turns any of our world models
(LeWM / DINO-WM / TDWM) into something the swm CEM/MPPI solvers can plan with.

The swm solvers require ONLY:  get_cost(info_dict, action_candidates) -> (B, S)
where action_candidates has shape (B, S, H, D_action) and lower cost = better. We compute a
goal-conditioned latent cost:

    z0  = model.encode_obs(current_pixels)          # (B, D)
    zg  = model.encode_obs(goal_pixels)             # (B, D)
    zT  = model.rollout_latent(z0, actions)[:, -1]  # roll each candidate, take terminal latent
    cost = ‖zT − zg‖²   (optionally + mean over the whole predicted trajectory)

This is exactly the DINO-WM / LeWM planning cost (distance to the goal embedding), and it is
model-agnostic: anything exposing `encode_obs` + `rollout_latent` works, including swm's own
LeWM/prejepa or a TD-MPC2 wrapper.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _get_current(info_dict):
    for k in ("pixels", "obs_pixels", "observation"):
        if k in info_dict and torch.is_tensor(info_dict[k]):
            return info_dict[k]
    raise KeyError(f"no current-observation image in info_dict keys={list(info_dict)}")


def _get_goal(info_dict):
    for k in ("goal_pixels", "goal", "goal_obs", "target"):
        if k in info_dict and torch.is_tensor(info_dict[k]):
            return info_dict[k]
    raise KeyError(f"no goal image in info_dict keys={list(info_dict)}")


class GoalConditionedCost(nn.Module):
    """Wrap a world model into the solver's Costable protocol.

    Args:
        model: object with encode_obs(pixels)->(N,D) and rollout_latent(z0,acts)->(N,H+1,D).
        dense: if True, add the mean per-step distance over the trajectory (denser signal),
               else use only the terminal-latent distance.
        metric: 'l2' (squared) or 'cosine'.
    """
    def __init__(self, model, dense=False, metric="l2"):
        super().__init__()
        self.model = model
        self.dense = dense
        self.metric = metric
        self._cached_zg = None  # (B, D) pre-encoded goal; set once per episode via set_goal()

    @property
    def device(self):
        return getattr(self.model, "device", next(self.model.parameters()).device)

    @torch.no_grad()
    def set_goal(self, pixels: torch.Tensor) -> None:
        """Pre-encode and cache the goal embedding. Call once per episode after env reset.

        Args:
            pixels: (1, C, H, W) goal image tensor (ImageNet-normalized, CHW).
        """
        self._cached_zg = self.model.encode_obs(pixels.to(self.device).float())

    def _dist(self, a, b):
        if self.metric == "cosine":
            a = torch.nn.functional.normalize(a, dim=-1)
            b = torch.nn.functional.normalize(b, dim=-1)
            return 1.0 - (a * b).sum(-1)
        return (a - b).pow(2).sum(-1)

    @torch.no_grad()
    def get_cost(self, info_dict, action_candidates):
        dev = self.device
        cur = _get_current(info_dict).to(dev).float()
        acts = action_candidates.to(dev).float()                  # (B, S, H, Da)
        B, S, H, Da = acts.shape
        # The CEM/MPPI solver expands infos by num_samples before calling get_cost, so
        # pixels arrive as (B, S, T, C, H, W). We only need one obs per env for z0/zg:
        # collapse sample and time dims, keeping the last time frame per env.
        def _to_4d(x):
            while x.ndim > 4:
                x = x[:, 0] if x.ndim == 6 else x[:, -1]
            return x
        cur = _to_4d(cur)

        # Reconcile the solver's per-step action dim with the model's expected input.
        # PlanConfig.action_block (=frameskip) means each planned action drives action_block
        # env steps; the model's action encoder consumes frameskip·raw_action_dim. If the
        # solver hands us the raw dim, tile it action_block times ("action repeated").
        in_dim = getattr(self.model, "action_input_dim", Da)
        if Da != in_dim:
            if in_dim % Da == 0:
                acts = acts.repeat(1, 1, 1, in_dim // Da)
                Da = in_dim
            else:
                raise ValueError(f"action dim {Da} incompatible with model input {in_dim}; "
                                 f"set PlanConfig.action_block = frameskip")

        z0 = self.model.encode_obs(cur)                           # (B, D)

        # Use pre-encoded goal if set (OGBScene doesn't expose goal pixels in info dict;
        # call set_goal() once per episode with the rendered goal image from the raw env).
        if self._cached_zg is not None:
            zg = self._cached_zg                                  # (1, D) or (B, D)
            if zg.shape[0] != B:
                zg = zg.expand(B, -1)
        else:
            goal = _get_goal(info_dict).to(dev).float()
            goal = _to_4d(goal)
            zg = self.model.encode_obs(goal)                      # (B, D)
        D = z0.shape[-1]

        z0_rep = z0.unsqueeze(1).expand(B, S, D).reshape(B * S, D)
        zg_rep = zg.unsqueeze(1).expand(B, S, D).reshape(B * S, D)
        acts_flat = acts.reshape(B * S, H, Da)

        traj = self.model.rollout_latent(z0_rep, acts_flat)       # (B*S, H+1, D)
        cost = self._dist(traj[:, -1], zg_rep)                    # terminal
        if self.dense:
            step = self._dist(traj, zg_rep.unsqueeze(1)).mean(dim=1)
            cost = cost + step
        return cost.reshape(B, S)

    # Not Actionable: no get_action -> solvers use their own warm-start init.


def build_cost(model, dense=False, metric="l2"):
    return GoalConditionedCost(model, dense=dense, metric=metric)