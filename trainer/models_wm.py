"""
models_wm.py — world-model implementations behind one MPC-friendly interface.

Three models share a single adapter interface so the CEM/MPPI evaluator is model-agnostic:

    z          = model.encode_obs(pixels)              # (N,C,H,W) -> (N, D)
    z_traj     = model.rollout_latent(z0, actions)     # (N,D),(N,H,Da) -> (N, H+1, D)
    loss, logs = model.training_step(batch)            # for training on scene_data
    model.action_input_dim                             # frameskip * raw action dim

Implemented here:
  • LeWMWrapper — thin adapter over the swm LeWM (trainable ViT-tiny + JEPA predictor + SIGReg).
  • DINOWM      — DINO-WM (Zhou et al. 2025): FROZEN DINOv2 patch features + an action-
                  conditioned transformer latent-dynamics predictor, L2 teacher-forcing loss.
  • TDWM        — TD-JEPA-style (Temporal-Difference JEPA, arXiv 2510.00739): a trainable
                  encoder + one-step latent dynamics used for planning, trained with a
                  TEMPORAL-DIFFERENCE latent objective (bootstrapped successor target via an
                  EMA target network) on top of one-step consistency, + a variance floor to
                  resist collapse. NOTE: this is a faithful *inspiration* implementation — no
                  official TDWM repo. swm's in-repo temporal-difference baseline is TD-MPC2;
                  swm's DINO-WM lives in `stable_worldmodel.wm.prejepa`. Either can be dropped
                  in behind the same adapter if you prefer the reference versions.

All three produce a latent whose euclidean distance to a goal latent is the planning cost
(see wm_cost.GoalConditionedCost).
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ══════════════════════════════════════════════════════════════════════════════
#  shared pieces
# ══════════════════════════════════════════════════════════════════════════════
def _vit_encoder(size="tiny", patch_size=14, image_size=224):
    """Trainable ViT (stable_pretraining), same backbone family as LeWM."""
    from stable_pretraining.backbone.utils import vit_hf
    enc = vit_hf(size=size, patch_size=patch_size, image_size=image_size,
                 pretrained=False, use_mask_token=False)
    dim = enc.config.hidden_size
    return enc, dim


class ActionMLP(nn.Module):
    """Embed a (possibly frameskip-stacked) action vector into the latent width."""
    def __init__(self, in_dim, emb_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, emb_dim))

    def forward(self, a):
        return self.net(a)


class DynamicsMLP(nn.Module):
    """One-step residual latent dynamics: z_{t+1} = z_t + f(z_t, a_t)."""
    def __init__(self, dim, act_dim, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + act_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim))

    def forward(self, z, a_emb):
        return z + self.net(torch.cat([z, a_emb], dim=-1))


def _variance_floor(z, eps=1e-4, target=1.0):
    """VICReg-style hinge that keeps per-dim std ≥ target (anti-collapse)."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(target - std).mean()


def _prep_pixels(x):
    """Accept (N,C,H,W) or (N,T,C,H,W)/(N,1,C,H,W); return (N,C,H,W) using the last frame."""
    if x.ndim == 5:
        x = x[:, -1]
    return x


# ══════════════════════════════════════════════════════════════════════════════
#  LeWM adapter (wraps the swm LeWM so the evaluator treats all models uniformly)
# ══════════════════════════════════════════════════════════════════════════════
class LeWMWrapper(nn.Module):
    def __init__(self, lewm, action_input_dim, history_size=3):
        super().__init__()
        self.model = lewm
        self.action_input_dim = action_input_dim
        self.history_size = history_size

    @property
    def device(self):
        return next(self.parameters()).device

    def encode_obs(self, pixels):
        pixels = _prep_pixels(pixels).unsqueeze(1)          # (N,1,C,H,W)
        out = self.model.encode({"pixels": pixels})
        return out["emb"][:, 0]                             # (N, D)

    @torch.no_grad()
    def rollout_latent(self, z0, actions):
        """Autoregressive latent rollout with the predictor's history window (mirrors the
        aligned-action closure used during PushT rollouts)."""
        N, H, _ = actions.shape
        HS = self.history_size
        emb_hist = [z0 for _ in range(HS)]
        act_hist = [torch.zeros(N, self.action_input_dim, device=z0.device)
                    for _ in range(HS - 1)]
        traj = [z0]
        for t in range(H):
            a_t = actions[:, t]
            act_win = torch.stack(act_hist + [a_t], dim=1)          # (N, HS, Da)
            emb_win = torch.stack(emb_hist[-HS:], dim=1)            # (N, HS, D)
            act_emb = self.model.action_encoder(act_win)
            nxt = self.model.predict(emb_win, act_emb)[:, -1]       # (N, D)
            traj.append(nxt)
            emb_hist.append(nxt)
            if HS > 1:
                act_hist.pop(0); act_hist.append(a_t)
        return torch.stack(traj, dim=1)                            # (N, H+1, D)

    def training_step(self, batch):
        raise NotImplementedError("Train LeWM with train_lewm_scene.py.")


# ══════════════════════════════════════════════════════════════════════════════
#  DINO-WM — frozen DINOv2 + action-conditioned latent predictor
# ══════════════════════════════════════════════════════════════════════════════
class DINOWM(nn.Module):
    """DINO-WM: frozen DINOv2 features, transformer predictor over patch tokens + an action
    token, one-step L2 teacher-forcing. The planning latent is the mean-pooled patch feature
    (goal cost = pooled feature distance)."""
    def __init__(self, action_input_dim, dino_name="facebook/dinov2-small",
                 pred_depth=4, pred_heads=6, history_size=3):
        super().__init__()
        from transformers import Dinov2Model
        self.encoder = Dinov2Model.from_pretrained(dino_name)
        self.encoder.eval().requires_grad_(False)
        self.dim = self.encoder.config.hidden_size
        self.history_size = history_size
        self.action_input_dim = action_input_dim
        self.action_emb = ActionMLP(action_input_dim, self.dim)
        layer = nn.TransformerEncoderLayer(self.dim, pred_heads, dim_feedforward=4 * self.dim,
                                           batch_first=True, activation="gelu")
        self.predictor = nn.TransformerEncoder(layer, pred_depth)
        self.head = nn.Linear(self.dim, self.dim)

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def _patches(self, pixels):
        pixels = _prep_pixels(pixels).to(self.device)
        out = self.encoder(pixel_values=pixels)
        return out.last_hidden_state[:, 1:]                        # (N, P, D) drop CLS

    def encode_obs(self, pixels):
        return self._patches(pixels).mean(dim=1)                   # (N, D) pooled

    def _predict_patches(self, patches, a_emb):
        """One-step next-patch prediction: append an action token, transformer, read patches."""
        N, P, D = patches.shape
        tok = torch.cat([patches, a_emb.unsqueeze(1)], dim=1)      # (N, P+1, D)
        y = self.predictor(tok)[:, :P]
        return patches + self.head(y)                              # residual

    @torch.no_grad()
    def rollout_latent(self, z0, actions):
        """z0 is a POOLED latent; DINO-WM rolls in patch space, but for planning we only need
        pooled distances. We approximate the pooled rollout with a pooled dynamics surrogate:
        apply the predictor to a single pooled 'patch' token. (For exact patch-space rollout,
        use swm.wm.prejepa.)"""
        N, H, _ = actions.shape
        z = z0
        traj = [z]
        for t in range(H):
            a_emb = self.action_emb(actions[:, t])
            z = self._predict_patches(z.unsqueeze(1), a_emb).squeeze(1)
            traj.append(z)
        return torch.stack(traj, dim=1)

    def training_step(self, batch):
        pixels = batch["pixels"].to(self.device)                  # (B,T,C,H,W)
        action = torch.nan_to_num(batch["action"], 0.0).to(self.device)  # (B,T,Da)
        B, T = pixels.shape[:2]
        with torch.no_grad():
            patches = self._patches(pixels.reshape(B * T, *pixels.shape[2:]))
            patches = patches.reshape(B, T, *patches.shape[1:])   # (B,T,P,D)
        loss = 0.0
        n = 0
        for t in range(T - 1):
            a_emb = self.action_emb(action[:, t])
            pred = self._predict_patches(patches[:, t], a_emb)
            loss = loss + F.mse_loss(pred, patches[:, t + 1])
            n += 1
        loss = loss / max(1, n)
        return loss, {"pred": float(loss)}


# ══════════════════════════════════════════════════════════════════════════════
#  TDWM — TD-JEPA-style temporal-difference JEPA world model
# ══════════════════════════════════════════════════════════════════════════════
class TDWM(nn.Module):
    """Temporal-Difference JEPA world model.

    Objects:
      encoder f: obs -> z (trainable ViT-tiny, CLS token)
      dynamics g: (z, a) -> z'  (one-step, residual)     — used for planning rollouts
      successor h: (z, a) -> ψ   with EMA target h⁻       — carries the TD signal

    Losses (per transition (z_t, a_t, z_{t+1}, a_{t+1})):
      consistency: ‖g(z_t,a_t) − sg z_{t+1}‖²                         (one-step latent match)
      TD:          ‖h(z_t,a_t) − sg( z_{t+1} + γ·h⁻(z_{t+1},a_{t+1}) )‖²   (bootstrapped)
      variance floor on z (anti-collapse; encoder is trainable)

    The TD term makes the representation predictive of *long-horizon* latent dynamics (a
    discounted successor of future latents), not just one step — the TD-JEPA idea. Planning
    uses g only, so TDWM exposes the same encode/rollout interface as the other models.
    """
    def __init__(self, action_input_dim, embed_dim=192, img_size=224, patch_size=14,
                 encoder_scale="tiny", gamma=0.9, ema=0.99, td_weight=1.0, var_weight=1.0):
        super().__init__()
        self.encoder, enc_dim = _vit_encoder(encoder_scale, patch_size, img_size)
        self.proj = nn.Identity() if enc_dim == embed_dim else nn.Linear(enc_dim, embed_dim)
        self.dim = embed_dim
        self.action_input_dim = action_input_dim
        self.action_emb = ActionMLP(action_input_dim, embed_dim)
        self.dynamics = DynamicsMLP(embed_dim, embed_dim)
        self.successor = DynamicsMLP(embed_dim, embed_dim)
        self.successor_tgt = DynamicsMLP(embed_dim, embed_dim)
        self.successor_tgt.load_state_dict(self.successor.state_dict())
        self.successor_tgt.requires_grad_(False)
        self.gamma, self.ema = gamma, ema
        self.td_weight, self.var_weight = td_weight, var_weight

    @property
    def device(self):
        return next(self.parameters()).device

    def _encode(self, pixels):
        pixels = _prep_pixels(pixels).to(next(self.encoder.parameters()).dtype)
        out = self.encoder(pixels, interpolate_pos_encoding=True)
        return self.proj(out.last_hidden_state[:, 0])              # CLS -> (N, D)

    def encode_obs(self, pixels):
        return self._encode(pixels)

    @torch.no_grad()
    def rollout_latent(self, z0, actions):
        N, H, _ = actions.shape
        z = z0
        traj = [z]
        for t in range(H):
            z = self.dynamics(z, self.action_emb(actions[:, t]))
            traj.append(z)
        return torch.stack(traj, dim=1)

    @torch.no_grad()
    def _ema_update(self):
        for p, pt in zip(self.successor.parameters(), self.successor_tgt.parameters()):
            pt.mul_(self.ema).add_(p, alpha=1 - self.ema)

    def training_step(self, batch):
        pixels = batch["pixels"].to(self.device)                  # (B,T,C,H,W)
        action = torch.nan_to_num(batch["action"], 0.0).to(self.device)
        B, T = pixels.shape[:2]
        z = self._encode(pixels.reshape(B * T, *pixels.shape[2:])).reshape(B, T, self.dim)
        a = self.action_emb(action.reshape(B * T, -1)).reshape(B, T, self.dim)

        cons = td = 0.0
        n = 0
        for t in range(T - 1):
            z_t, z_n, a_t = z[:, t], z[:, t + 1].detach(), a[:, t]
            cons = cons + F.mse_loss(self.dynamics(z_t, a_t), z_n)
            # TD successor target: z_{t+1} + γ h⁻(z_{t+1}, a_{t+1})
            if t + 1 < T - 1:
                with torch.no_grad():
                    tgt = z_n + self.gamma * self.successor_tgt(z_n, a[:, t + 1])
            else:
                tgt = z_n
            td = td + F.mse_loss(self.successor(z_t, a_t), tgt.detach())
            n += 1
        cons, td = cons / max(1, n), td / max(1, n)
        var = _variance_floor(z.reshape(B * T, self.dim))
        loss = cons + self.td_weight * td + self.var_weight * var
        self._ema_update()
        return loss, {"cons": float(cons), "td": float(td), "var": float(var)}


# ══════════════════════════════════════════════════════════════════════════════
#  factory
# ══════════════════════════════════════════════════════════════════════════════
def build_model(kind, action_input_dim, embed_dim=192, img_size=224, patch_size=14,
                encoder_scale="tiny", lewm_ckpt=None, dino_name="facebook/dinov2-small",
                history_size=3, **kw):
    """kind ∈ {'lewm','dinowm','tdwm'} -> a model exposing the adapter interface."""
    kind = kind.lower()
    if kind == "lewm":
        from train_lewm_scene import build_lewm
        lewm = build_lewm(action_input_dim, embed_dim, img_size, patch_size, encoder_scale)
        if lewm_ckpt:
            sd = torch.load(lewm_ckpt, map_location="cpu")
            lewm.load_state_dict(sd, strict=False)
        return LeWMWrapper(lewm, action_input_dim, history_size=history_size)
    if kind == "dinowm":
        return DINOWM(action_input_dim, dino_name=dino_name, history_size=history_size)
    if kind == "tdwm":
        return TDWM(action_input_dim, embed_dim=embed_dim, img_size=img_size,
                    patch_size=patch_size, encoder_scale=encoder_scale, **kw)
    raise ValueError(f"unknown model kind '{kind}' (lewm|dinowm|tdwm)")