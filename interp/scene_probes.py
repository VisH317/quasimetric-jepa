"""
scene_probes.py — Linear probes + PCA trajectory analysis for the LeWM Scene model.

Probes
------
  Regression (R²):    block_pos (3D), effector_pos (3D), drawer_pos, window_pos,
                      drawer_vel, window_vel, joint_vel (6D), block_dist_to_goal,
                      block_yaw, effector_yaw
  Classification (AUC): button_0_state, button_1_state, gripper_contact,
                         drawer_open (>0.05), window_open (>0.05)

Figures
-------
  fig_01_probe_summary.png       — bar chart R²/AUC for every feature
  fig_02_pca_time.png            — 2D PCA trajectories coloured by timestep
  fig_03_pca_state.png           — 2D PCA coloured by drawer-open state
  fig_04_straightening.png       — chord/arc ratio: GT vs model rollout
  fig_05_rollout_overlay.png     — imagined rollout vs GT in PCA space

Usage (run from trainer/):
    python ../interp/scene_probes.py \
        --ckpt checkpoints/lewm_full/lewm_scene_final_best.pt \
        --dataset scene_train_500.lance \
        --n 3000 \
        --n-traj 30 \
        --traj-len 40 \
        --out-dir ../probe_outputs/scene_lewm
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── allow importing trainer modules when run from trainer/ ───────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "trainer"))


# ══════════════════════════════════════════════════════════════════════════════
#  model loading
# ══════════════════════════════════════════════════════════════════════════════
def load_model(ckpt_path: str, action_input_dim: int = 25, device=None):
    import torch
    from functools import partial
    import torch.nn as nn
    from stable_pretraining.backbone.utils import vit_hf
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Predictor, Embedder, MLP
    from models_wm import LeWMWrapper

    if device is None:
        device = (torch.device("cuda") if torch.cuda.is_available() else
                  torch.device("mps") if torch.backends.mps.is_available() else
                  torch.device("cpu"))

    embed_dim = 192
    encoder = vit_hf(size="tiny", patch_size=14, image_size=224,
                     pretrained=False, use_mask_token=False)
    predictor = Predictor(num_frames=3, input_dim=embed_dim, hidden_dim=embed_dim,
                          output_dim=embed_dim, depth=6, heads=16, mlp_dim=2048,
                          dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = Embedder(input_dim=action_input_dim, emb_dim=embed_dim)
    bn = partial(nn.BatchNorm1d)
    projector = MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn)
    pred_proj = MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn)
    lewm = LeWM(encoder, predictor, action_encoder, projector, pred_proj)

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    lewm.load_state_dict(sd, strict=True)
    model = LeWMWrapper(lewm, action_input_dim, history_size=3).to(device).eval()
    print(f"[model] loaded {ckpt_path}  device={device}")
    return model, device


# ══════════════════════════════════════════════════════════════════════════════
#  dataset loading
# ══════════════════════════════════════════════════════════════════════════════
PRIV_KEYS = [
    "privileged/block_0_pos",
    "privileged/block_0_yaw",
    "privileged/button_0_state",
    "privileged/button_1_state",
    "privileged/drawer_pos",
    "privileged/drawer_vel",
    "privileged/window_pos",
    "privileged/window_vel",
    "privileged/target_block_pos",
    "privileged/target_drawer_pos",
]
PROPRIO_KEYS = [
    "proprio/effector_pos",
    "proprio/effector_yaw",
    "proprio/gripper_contact",
    "proprio/gripper_vel",
    "proprio/joint_vel",
]
ALL_EXTRA_KEYS = PRIV_KEYS + PROPRIO_KEYS + ["action"]


def get_transform(img_size=224):
    import torch
    import stable_pretraining as spt
    from torchvision.transforms import v2 as T
    stats = spt.data.dataset_stats.ImageNet
    return T.Compose([
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Normalize(**stats),
        T.Resize(size=img_size),
    ])


def load_frames(dataset_path: str, n: int, seed: int = 0):
    """Load n single-step frames with pixels + all privileged/proprio keys.
    Returns: pixels (N,3,224,224) uint8,  meta dict of arrays (N,...)
    """
    import stable_worldmodel as swm

    ds = swm.data.load_dataset(
        dataset_path, transform=None, num_steps=1, frameskip=1,
        keys_to_load=["pixels"] + [k for k in ALL_EXTRA_KEYS
                                    if k in _available_keys(dataset_path)])
    total = len(ds)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(total, size=min(n, total), replace=False)
    idxs.sort()

    pixels_list, meta = [], {k: [] for k in ALL_EXTRA_KEYS}
    for i in idxs:
        row = ds[i]
        pixels_list.append(np.array(row["pixels"])[0])       # (3,224,224)
        for k in ALL_EXTRA_KEYS:
            v = row.get(k)
            if v is not None:
                meta[k].append(np.array(v)[0])               # drop time-dim

    pixels = np.stack(pixels_list)                            # (N,3,224,224)
    meta = {k: np.stack(v) for k, v in meta.items() if v}
    print(f"[data] loaded {len(pixels)} frames from {Path(dataset_path).name}")
    return pixels, meta


def load_episode_trajectories(dataset_path: str, n_traj: int, traj_len: int, seed: int = 0):
    """Load n_traj contiguous sequences of traj_len steps (pixels + action + state).
    Returns: pixels (E,T,3,224,224), actions (E,T,5), meta dict (E,T,...)
    """
    import stable_worldmodel as swm

    keys_avail = _available_keys(dataset_path)
    extra = [k for k in ALL_EXTRA_KEYS if k in keys_avail]
    ds = swm.data.load_dataset(
        dataset_path, transform=None, num_steps=traj_len, frameskip=1,
        keys_to_load=["pixels"] + extra)
    total = len(ds)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(total, size=min(n_traj, total), replace=False)

    trajs_pix, trajs_act, trajs_meta = [], [], {k: [] for k in extra}
    for i in idxs:
        row = ds[i]
        trajs_pix.append(np.array(row["pixels"]))             # (T,3,224,224)
        if "action" in row:
            trajs_act.append(np.array(row["action"]))         # (T,5)
        for k in extra:
            v = row.get(k)
            if v is not None:
                trajs_meta[k].append(np.array(v))             # (T,...)

    out_pix = np.stack(trajs_pix)                             # (E,T,3,224,224)
    out_act = np.stack(trajs_act) if trajs_act else None      # (E,T,5)
    out_meta = {k: np.stack(v) for k, v in trajs_meta.items() if v}
    print(f"[data] loaded {len(out_pix)} trajectories × {traj_len} steps")
    return out_pix, out_act, out_meta


def _available_keys(dataset_path: str) -> set[str]:
    import stable_worldmodel as swm
    try:
        ds = swm.data.load_dataset(dataset_path, transform=None, num_steps=1,
                                    frameskip=1, keys_to_load=None)
        return set(ds[0].keys())
    except Exception:
        return set()


# ══════════════════════════════════════════════════════════════════════════════
#  encoding
# ══════════════════════════════════════════════════════════════════════════════
@np.errstate(all="ignore")
def encode_frames(model, pixels_np: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    """pixels_np (N,3,H,W) uint8 → Z (N,D) float32 numpy"""
    import torch
    from PIL import Image as PILImage
    tfm = get_transform()
    N = len(pixels_np)
    Z = []
    for start in range(0, N, batch_size):
        batch = pixels_np[start:start + batch_size]
        imgs = []
        for img in batch:
            pil = PILImage.fromarray(img.transpose(1, 2, 0))   # HWC uint8
            imgs.append(tfm(pil))
        t = torch.stack(imgs).to(device)                        # (B,3,H,W)
        with torch.no_grad():
            z = model.encode_obs(t).cpu().numpy()
        Z.append(z)
    Z = np.concatenate(Z)
    print(f"[encode] {N} frames → Z {Z.shape}")
    return Z


def encode_trajectories(model, pixels_traj: np.ndarray, device,
                         batch_size: int = 32) -> np.ndarray:
    """pixels_traj (E,T,3,H,W) uint8 → Z (E,T,D)"""
    import torch
    from PIL import Image as PILImage
    tfm = get_transform()
    E, T = pixels_traj.shape[:2]
    Z = np.zeros((E, T, 192), dtype=np.float32)
    for e in range(E):
        imgs = []
        for t in range(T):
            pil = PILImage.fromarray(pixels_traj[e, t].transpose(1, 2, 0))
            imgs.append(tfm(pil))
        t_batch = torch.stack(imgs).to(device)
        with torch.no_grad():
            z = model.encode_obs(t_batch).cpu().numpy()
        Z[e] = z
        if (e + 1) % 5 == 0:
            print(f"  [encode_traj] {e+1}/{E}", flush=True)
    return Z


def rollout_from_z0(model, Z_traj: np.ndarray, actions_np: np.ndarray, device) -> np.ndarray:
    """Roll out the model from each episode's z_0 using GT actions.
    Z_traj (E,T,D), actions_np (E,T,5) → Z_pred (E,T,D)
    """
    import torch
    E, T, D = Z_traj.shape
    Z_pred = np.zeros_like(Z_traj)
    action_input_dim = model.action_input_dim           # frameskip * raw_dim = 25 here? No — 5
    # actions from dataset are raw (5-dim); model expects action_input_dim = frameskip*5=25
    # but during rollout we use the raw actions tiled to match
    # Actually LeWMWrapper.rollout_latent takes (N, H, Da) where Da=action_input_dim
    # For single-step (frameskip=1) data, we pad to action_input_dim by tiling
    frameskip = model.action_input_dim // actions_np.shape[-1] if actions_np.shape[-1] < model.action_input_dim else 1
    acts = np.repeat(actions_np, frameskip, axis=-1)    # (E,T,action_input_dim)

    for e in range(E):
        z0 = torch.from_numpy(Z_traj[e, 0:1]).to(device)   # (1,D)
        a = torch.from_numpy(acts[e:e+1]).float().to(device) # (1,T,Da)
        with torch.no_grad():
            traj = model.rollout_latent(z0, a)               # (1,T+1,D)
        Z_pred[e] = traj[0, :T].cpu().numpy()
    return Z_pred


# ══════════════════════════════════════════════════════════════════════════════
#  linear probes
# ══════════════════════════════════════════════════════════════════════════════
def _probe_reg(Z, y, test_frac=0.25, seed=0):
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(Z, y, test_size=test_frac,
                                                random_state=seed)
    m = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0]).fit(X_tr, y_tr)
    return r2_score(y_te, m.predict(X_te))


def _probe_cls(Z, y, test_frac=0.25, seed=0):
    from sklearn.model_selection import train_test_split
    if len(np.unique(y)) < 2:
        return float("nan")
    X_tr, X_te, y_tr, y_te = train_test_split(Z, y, test_size=test_frac,
                                                random_state=seed, stratify=y)
    m = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]
    return roc_auc_score(y_te, prob)


def build_features(meta: dict):
    """Return list of (name, y_array, kind) tuples for all probe targets."""
    feats = []

    def add(name, arr, kind):
        arr = np.array(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        feats.append((name, arr, kind))

    # positions (regression)
    for k, name in [
        ("privileged/block_0_pos",   "block_pos_3D"),
        ("proprio/effector_pos",     "effector_pos_3D"),
    ]:
        if k in meta:
            add(name, meta[k], "reg")   # multi-output R²

    for k, name in [
        ("privileged/drawer_pos",    "drawer_pos"),
        ("privileged/window_pos",    "window_pos"),
        ("privileged/block_0_yaw",   "block_yaw"),
        ("proprio/effector_yaw",     "effector_yaw"),
    ]:
        if k in meta:
            add(name, meta[k].ravel(), "reg")

    # velocities (regression)
    for k, name in [
        ("privileged/drawer_vel",    "drawer_vel"),
        ("privileged/window_vel",    "window_vel"),
        ("proprio/gripper_vel",      "gripper_vel"),
        ("proprio/joint_vel",        "joint_vel_6D"),
    ]:
        if k in meta:
            arr = meta[k]
            y = arr.ravel() if arr.shape[-1] == 1 else arr
            add(name, y, "reg")

    # goal distance (regression)
    if "privileged/block_0_pos" in meta and "privileged/target_block_pos" in meta:
        dist = np.linalg.norm(meta["privileged/block_0_pos"] -
                              meta["privileged/target_block_pos"], axis=-1)
        add("block_dist_to_goal", dist, "reg")
    if "privileged/drawer_pos" in meta and "privileged/target_drawer_pos" in meta:
        dist = np.abs(meta["privileged/drawer_pos"].ravel() -
                      meta["privileged/target_drawer_pos"].ravel())
        add("drawer_dist_to_goal", dist, "reg")

    # binary states (classification)
    for k, name in [
        ("privileged/button_0_state", "button_0"),
        ("privileged/button_1_state", "button_1"),
        ("proprio/gripper_contact",   "gripper_contact"),
    ]:
        if k in meta:
            add(name, (meta[k].ravel() > 0.5).astype(int), "cls")

    if "privileged/drawer_pos" in meta:
        add("drawer_open", (meta["privileged/drawer_pos"].ravel() > 0.05).astype(int), "cls")
    if "privileged/window_pos" in meta:
        add("window_open", (meta["privileged/window_pos"].ravel() > 0.05).astype(int), "cls")

    return feats


def run_probes(Z: np.ndarray, feats: list, seed: int = 0) -> list[dict]:
    results = []
    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)
    for name, y, kind in feats:
        if y.ndim > 1 and y.shape[-1] > 1:
            # multi-output: average R² across dims
            scores = [_probe_reg(Zs, y[:, d], seed=seed) for d in range(y.shape[-1])]
            score = float(np.mean(scores))
        elif kind == "reg":
            score = _probe_reg(Zs, y.ravel(), seed=seed)
        else:
            score = _probe_cls(Zs, y.ravel(), seed=seed)
        metric = "R²" if kind == "reg" else "AUC"
        print(f"  {name:30s} {metric}={score:+.3f}")
        results.append({"name": name, "score": score, "kind": kind})
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  figures
# ══════════════════════════════════════════════════════════════════════════════
def fig_probe_summary(results: list[dict], out_path: Path):
    fig, ax = plt.subplots(figsize=(10, max(4, len(results) * 0.4)))
    names = [r["name"] for r in results]
    scores = [r["score"] for r in results]
    kinds = [r["kind"] for r in results]
    colors = ["#4c72b0" if k == "reg" else "#dd8452" for k in kinds]
    labels = [f"R²={s:+.3f}" if k == "reg" else f"AUC={s:.3f}"
              for s, k in zip(scores, kinds)]
    bars = ax.barh(range(len(names)), scores, color=colors, edgecolor="white", height=0.7)
    for i, (bar, lbl) in enumerate(zip(bars, labels)):
        ax.text(bar.get_width() + 0.01, i, lbl, va="center", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(0.5, color="gray", lw=0.5, linestyle="--")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Score"); ax.set_xlim(-0.15, 1.15)
    blue_patch = plt.Rectangle((0,0),1,1, fc="#4c72b0", label="Regression (R²)")
    orange_patch = plt.Rectangle((0,0),1,1, fc="#dd8452", label="Classification (AUC)")
    ax.legend(handles=[blue_patch, orange_patch], loc="lower right", fontsize=9)
    ax.set_title("LeWM Scene — Linear probe summary (standardized latents)", fontsize=11)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


def _fit_pca(Z_all: np.ndarray, n_components: int = 2):
    pca = PCA(n_components=n_components, random_state=0)
    pca.fit(Z_all)
    return pca


def fig_pca_time(Z_traj: np.ndarray, pca, out_path: Path, max_traj: int = 20):
    """Each trajectory coloured by normalised timestep (0=start, 1=end)."""
    E, T, _ = Z_traj.shape
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = cm.get_cmap("plasma")
    for e in range(min(E, max_traj)):
        pts = pca.transform(Z_traj[e])              # (T,2)
        colors = [cmap(t / (T - 1)) for t in range(T)]
        for t in range(T - 1):
            ax.plot(pts[t:t+2, 0], pts[t:t+2, 1], color=colors[t], lw=1.2, alpha=0.7)
        ax.scatter(pts[0, 0], pts[0, 1], c="green", s=25, zorder=5)
        ax.scatter(pts[-1, 0], pts[-1, 1], c="red",   s=25, zorder=5)
    sm = cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Normalised timestep (0→1)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("LeWM Scene — PCA trajectories coloured by time")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


def fig_pca_state(Z_traj: np.ndarray, meta_traj: dict, pca, out_path: Path,
                  state_key: str = "privileged/drawer_pos", thresh: float = 0.05,
                  max_traj: int = 25):
    """Trajectories; each point coloured by binary object state."""
    E, T, _ = Z_traj.shape
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = {0: "#4c72b0", 1: "#dd8452"}
    legend_drawn = set()
    state_arr = meta_traj.get(state_key)   # (E,T) or (E,T,1)
    if state_arr is None:
        print(f"  [warn] {state_key} not found, skipping fig_pca_state")
        plt.close(fig); return
    if state_arr.ndim == 3:
        state_arr = state_arr[:, :, 0]     # (E,T)

    for e in range(min(E, max_traj)):
        pts = pca.transform(Z_traj[e])
        for t in range(T - 1):
            s = int(state_arr[e, t] > thresh)
            label = ("open" if state_key.endswith("pos") else "1") if s else "closed/0"
            lbl = f"drawer {'open' if s else 'closed'}" if "drawer" in state_key else str(s)
            ax.plot(pts[t:t+2, 0], pts[t:t+2, 1],
                    color=cmap[s], lw=1.2, alpha=0.65,
                    label=lbl if lbl not in legend_drawn else "_")
            legend_drawn.add(lbl)

    handles = [plt.Line2D([0],[0], color=cmap[0], lw=2, label="drawer closed"),
               plt.Line2D([0],[0], color=cmap[1], lw=2, label="drawer open")]
    ax.legend(handles=handles, fontsize=9)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("LeWM Scene — PCA trajectories coloured by drawer state")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


def compute_straightness(Z: np.ndarray) -> float:
    """Z (T,D) → chord/arc ratio (1=straight, <1=curved)."""
    chord = np.linalg.norm(Z[-1] - Z[0]) + 1e-8
    arc = np.sum(np.linalg.norm(np.diff(Z, axis=0), axis=1)) + 1e-8
    return float(chord / arc)


def fig_straightening(Z_gt: np.ndarray, Z_pred: np.ndarray, out_path: Path):
    """Z_gt/Z_pred (E,T,D) — compare chord/arc ratios."""
    gt_s   = [compute_straightness(Z_gt[e])   for e in range(len(Z_gt))]
    pred_s = [compute_straightness(Z_pred[e]) for e in range(len(Z_pred))]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # violin / box
    ax = axes[0]
    ax.violinplot([gt_s, pred_s], positions=[0, 1], showmedians=True)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["GT trajectories", "Model rollouts"])
    ax.set_ylabel("Straightness (chord/arc)"); ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", lw=0.8, linestyle="--", label="perfect straight")
    ax.set_title("Trajectory straightness")

    # scatter GT vs pred per episode
    ax2 = axes[1]
    ax2.scatter(gt_s, pred_s, alpha=0.6, s=30)
    lo, hi = 0, 1.05
    ax2.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="y=x")
    ax2.set_xlabel("GT straightness"); ax2.set_ylabel("Model rollout straightness")
    ax2.set_xlim(lo, hi); ax2.set_ylim(lo, hi)
    ax2.set_title(f"GT mean={np.mean(gt_s):.3f}   Rollout mean={np.mean(pred_s):.3f}")

    print(f"[straight] GT   mean={np.mean(gt_s):.3f}  median={np.median(gt_s):.3f}")
    print(f"[straight] Pred mean={np.mean(pred_s):.3f}  median={np.median(pred_s):.3f}")
    fig.suptitle("LeWM Scene — Trajectory straightening analysis", fontsize=11)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


def fig_rollout_overlay(Z_gt: np.ndarray, Z_pred: np.ndarray, pca, out_path: Path,
                         n_show: int = 8):
    """Show GT (solid) vs model rollout (dashed) in PCA for n_show episodes."""
    E = min(len(Z_gt), n_show)
    colors = cm.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(9, 7))
    for e in range(E):
        c = colors[e % len(colors)]
        gt   = pca.transform(Z_gt[e])    # (T,2)
        pred = pca.transform(Z_pred[e])  # (T,2)
        ax.plot(gt[:, 0],   gt[:, 1],   color=c, lw=1.8, alpha=0.9, label=f"ep{e} GT" if e < 4 else "_")
        ax.plot(pred[:, 0], pred[:, 1], color=c, lw=1.4, alpha=0.7, linestyle="--",
                label=f"ep{e} rollout" if e < 4 else "_")
        ax.scatter(gt[0, 0],   gt[0, 1],   c=[c], s=40, marker="o", zorder=5)
        ax.scatter(gt[-1, 0],  gt[-1, 1],  c=[c], s=40, marker="*", zorder=5)
        ax.scatter(pred[-1, 0], pred[-1, 1], c=[c], s=25, marker="X", zorder=5)
    gt_line  = plt.Line2D([0],[0], color="gray", lw=2,   linestyle="-",  label="GT")
    pr_line  = plt.Line2D([0],[0], color="gray", lw=1.5, linestyle="--", label="Model rollout")
    start_pt = plt.Line2D([0],[0], marker="o", color="gray", linestyle="", ms=6, label="start")
    end_gt   = plt.Line2D([0],[0], marker="*", color="gray", linestyle="", ms=8, label="GT end")
    end_pr   = plt.Line2D([0],[0], marker="X", color="gray", linestyle="", ms=7, label="Rollout end")
    ax.legend(handles=[gt_line, pr_line, start_pt, end_gt, end_pr], fontsize=8, loc="best")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("LeWM Scene — GT vs model rollout in PCA (--=imagined)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Scene LeWM probes + PCA trajectory analysis")
    ap.add_argument("--ckpt",    required=True)
    ap.add_argument("--dataset", required=True, help="absolute path or file in cwd")
    ap.add_argument("--n",       type=int, default=3000, help="frames for probing")
    ap.add_argument("--n-traj",  type=int, default=30,  help="episode trajectories for PCA")
    ap.add_argument("--traj-len",type=int, default=40,  help="steps per trajectory")
    ap.add_argument("--out-dir", default="../probe_outputs/scene_lewm")
    ap.add_argument("--seed",    type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # resolve dataset path
    ds_path = args.dataset if os.path.isabs(args.dataset) else str(Path.cwd() / args.dataset)

    model, device = load_model(args.ckpt)

    # ── single-frame probes ───────────────────────────────────────────────────
    print("\n── single-frame probe encoding ─────────────────────────────────────")
    pixels, meta = load_frames(ds_path, args.n, seed=args.seed)
    Z = encode_frames(model, pixels, device)

    print("\n── linear probes ────────────────────────────────────────────────────")
    feats = build_features(meta)
    results = run_probes(Z, feats, seed=args.seed)
    fig_probe_summary(results, out_dir / "fig_01_probe_summary.png")

    # ── trajectory encoding ────────────────────────────────────────────────────
    print("\n── trajectory encoding ──────────────────────────────────────────────")
    pix_traj, act_traj, meta_traj = load_episode_trajectories(
        ds_path, args.n_traj, args.traj_len, seed=args.seed)
    Z_gt = encode_trajectories(model, pix_traj, device)   # (E,T,D)

    # ── PCA fit on all GT trajectory frames ────────────────────────────────────
    print("\n── PCA ───────────────────────────────────────────────────────────────")
    Z_flat = Z_gt.reshape(-1, Z_gt.shape[-1])
    pca = _fit_pca(Z_flat, n_components=2)
    ev = pca.explained_variance_ratio_
    print(f"  PC1={ev[0]*100:.1f}%  PC2={ev[1]*100:.1f}%  total={sum(ev)*100:.1f}%")
    fig_pca_time(Z_gt, pca, out_dir / "fig_02_pca_time.png")
    fig_pca_state(Z_gt, meta_traj, pca, out_dir / "fig_03_pca_state.png")

    # ── model rollout + straightening ──────────────────────────────────────────
    if act_traj is not None:
        print("\n── model rollouts ────────────────────────────────────────────────────")
        Z_pred = rollout_from_z0(model, Z_gt, act_traj, device)
        fig_straightening(Z_gt, Z_pred, out_dir / "fig_04_straightening.png")
        fig_rollout_overlay(Z_gt, Z_pred, pca, out_dir / "fig_05_rollout_overlay.png")
    else:
        print("  [skip] no actions in dataset — skipping rollout figures")

    print(f"\n[done] all figures → {out_dir}/")


if __name__ == "__main__":
    main()
