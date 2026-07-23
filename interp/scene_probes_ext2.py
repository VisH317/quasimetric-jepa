"""
scene_probes_ext2.py — Four mechanistic interpretability studies for LeWM Scene.

Studies
-------
  1. Temporal-delta probes    — probe (z_t − z_{t-1}) for velocity; tests implicit velocity
  2. Goal discriminability    — Spearman(||z_t−z_g||, state_dist_t) on changing episodes
  3. Probe-weight orthogonality — cosine-sim heatmap between feature probe vectors
  4. Action sensitivity       — Jacobian ||Δz||/||Δa|| per raw action dim

Figures
-------
  fig_12_delta_probes.png        — single-frame vs delta-embedding probe comparison
  fig_13_goal_discriminability.png — per-episode Spearman distribution + median curves
  fig_14_probe_orthogonality.png  — cosine-sim heatmap of probe weight vectors
  fig_15_action_sensitivity.png   — per action-dim sensitivity (mean + per-state violin)

Usage (from trainer/):
    python ../interp/scene_probes_ext2.py \
        --ckpt checkpoints/lewm_full/lewm_scene_final_best.pt \
        --dataset /abs/path/to/scene_train_500.lance \
        --n-pairs 3000  --n-traj 120  --traj-len 80 \
        --out-dir ../probe_outputs/scene_lewm
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent / "trainer"))
sys.path.insert(0, str(Path(__file__).parent))
from scene_probes import load_model, get_transform, encode_frames, _available_keys


# ══════════════════════════════════════════════════════════════════════════════
#  shared probe helpers
# ══════════════════════════════════════════════════════════════════════════════
def _reg(Z, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.25, random_state=seed)
    m = RidgeCV(alphas=[0.01, 0.1, 1., 10., 100.]).fit(Xtr, ytr)
    return float(r2_score(yte, m.predict(Xte))), m.coef_

def _cls(Z, y, seed=0):
    if len(np.unique(y)) < 2:
        return float("nan"), None
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.25, random_state=seed, stratify=y)
    m = LogisticRegression(C=1., max_iter=500, random_state=seed).fit(Xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])), m.coef_[0]

def _scale(Z):
    s = StandardScaler(); return s.fit_transform(Z), s


# ══════════════════════════════════════════════════════════════════════════════
#  data helpers
# ══════════════════════════════════════════════════════════════════════════════
_FRAME_KEYS = [
    "privileged/block_0_pos", "privileged/drawer_pos", "privileged/drawer_vel",
    "privileged/window_pos",  "privileged/window_vel",
    "privileged/button_0_state", "privileged/button_1_state",
    "proprio/effector_pos", "proprio/gripper_vel", "proprio/joint_vel",
    "privileged/target_block_pos", "privileged/target_drawer_pos",
]

def _load_consecutive_pairs(ds_path, n, seed=0):
    """Load n pairs of consecutive frames (t-1, t). Returns pixels_prev, pixels_curr,
    meta_prev, meta_curr (each frame's privileged features)."""
    import stable_worldmodel as swm
    avail = _available_keys(ds_path)
    keys  = [k for k in _FRAME_KEYS if k in avail]
    ds = swm.data.load_dataset(ds_path, transform=None, num_steps=2, frameskip=1,
                                keys_to_load=["pixels"] + keys)
    total = len(ds)
    rng = np.random.default_rng(seed)
    idxs = np.sort(rng.choice(total, size=min(n, total), replace=False))

    p0_list, p1_list = [], []
    m0, m1 = {k: [] for k in keys}, {k: [] for k in keys}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in idxs:
            row = ds[i]
            pix = np.array(row["pixels"])         # (2, 3, 224, 224)
            p0_list.append(pix[0]); p1_list.append(pix[1])
            for k in keys:
                v = row.get(k)
                if v is not None:
                    arr = np.array(v)             # (2, ...)
                    m0[k].append(arr[0]); m1[k].append(arr[1])

    p0 = np.stack(p0_list); p1 = np.stack(p1_list)
    m0 = {k: np.stack(v) for k, v in m0.items() if v}
    m1 = {k: np.stack(v) for k, v in m1.items() if v}
    print(f"[pairs] {len(p0)} consecutive pairs loaded")
    return p0, p1, m0, m1


def _load_trajectories(ds_path, n, T, seed=0):
    import stable_worldmodel as swm
    avail = _available_keys(ds_path)
    keys  = [k for k in _FRAME_KEYS + ["action"] if k in avail]
    ds = swm.data.load_dataset(ds_path, transform=None, num_steps=T, frameskip=1,
                                keys_to_load=["pixels"] + keys)
    total = len(ds)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(total, size=min(n, total), replace=False)

    trajs_pix, trajs_act, trajs_meta = [], [], {k: [] for k in keys if k != "action"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in idxs:
            row = ds[i]
            trajs_pix.append(np.array(row["pixels"]))
            if "action" in row:
                trajs_act.append(np.array(row["action"]))
            for k in trajs_meta:
                v = row.get(k)
                if v is not None:
                    trajs_meta[k].append(np.array(v))

    out_pix = np.stack(trajs_pix)
    out_act = np.stack(trajs_act) if trajs_act else None
    out_meta = {k: np.stack(v) for k, v in trajs_meta.items() if v}
    print(f"[trajs] {len(out_pix)} × {T} steps loaded")
    return out_pix, out_act, out_meta


def _encode_traj_batch(model, pix_traj, device):
    """pix_traj (E,T,3,H,W) → Z (E,T,D)"""
    import torch
    from PIL import Image as PILImage
    tfm = get_transform()
    E, T = pix_traj.shape[:2]
    Z = np.zeros((E, T, 192), dtype=np.float32)
    for e in range(E):
        imgs = []
        for t in range(T):
            pil = PILImage.fromarray(pix_traj[e, t].transpose(1, 2, 0))
            imgs.append(tfm(pil))
        with torch.no_grad():
            Z[e] = model.encode_obs(torch.stack(imgs).to(device)).cpu().numpy()
        if (e + 1) % 10 == 0:
            print(f"  [enc_traj] {e+1}/{E}", flush=True)
    return Z


# ══════════════════════════════════════════════════════════════════════════════
#  Study 1 — temporal delta probes
# ══════════════════════════════════════════════════════════════════════════════
def study_delta_probes(model, device, ds_path, n_pairs, out_path, seed=0):
    """
    Probe z_t alone, z_t − z_{t-1} alone, and [z_{t-1}; z_t] stacked for velocity features.
    Key question: does the model store velocity implicitly in the temporal delta?
    """
    p0, p1, m0, m1 = _load_consecutive_pairs(ds_path, n_pairs, seed)

    print("  encoding frame pairs ...", flush=True)
    Z0 = encode_frames(model, p0, device)    # z_{t-1}
    Z1 = encode_frames(model, p1, device)    # z_t
    dZ = Z1 - Z0                             # Δz = z_t − z_{t-1}
    Zh = np.concatenate([Z0, Z1], axis=1)    # history concat

    Zs1, _  = _scale(Z1)
    Zsd, _  = _scale(dZ)
    Zsh, _  = _scale(Zh)

    # velocity targets: both dataset-stored and derived from consecutive positions
    targets = []
    if "privileged/drawer_vel" in m1:
        targets.append(("drawer_vel   (stored)",   m1["privileged/drawer_vel"].ravel(),   "reg"))
    if "privileged/window_vel" in m1:
        targets.append(("window_vel   (stored)",   m1["privileged/window_vel"].ravel(),   "reg"))
    if "privileged/drawer_pos" in m0 and "privileged/drawer_pos" in m1:
        dpos = m1["privileged/drawer_pos"].ravel() - m0["privileged/drawer_pos"].ravel()
        targets.append(("drawer_vel   (derived Δpos)",  dpos,  "reg"))
    if "privileged/window_pos" in m0 and "privileged/window_pos" in m1:
        dpos = m1["privileged/window_pos"].ravel() - m0["privileged/window_pos"].ravel()
        targets.append(("window_vel   (derived Δpos)",  dpos,  "reg"))
    if "privileged/block_0_pos" in m0 and "privileged/block_0_pos" in m1:
        dpos = np.linalg.norm(m1["privileged/block_0_pos"] - m0["privileged/block_0_pos"], axis=-1)
        targets.append(("block_speed  (derived Δpos)",  dpos,  "reg"))
    if "proprio/effector_pos" in m0 and "proprio/effector_pos" in m1:
        dpos = np.linalg.norm(m1["proprio/effector_pos"] - m0["proprio/effector_pos"], axis=-1)
        targets.append(("effector_spd (derived Δpos)", dpos,  "reg"))
    if "proprio/joint_vel" in m1:
        jv = m1["proprio/joint_vel"]
        targets.append(("joint_vel    (stored)", jv,  "reg"))

    rows, r_single, r_delta, r_hist = [], [], [], []
    print(f"\n  {'Feature':35s}  {'single':>7}  {'delta':>7}  {'hist':>7}  {'best'}")
    print(f"  {'-'*35}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*4}")
    for name, y, kind in targets:
        if y.ndim > 1 and y.shape[-1] > 1:
            def _mr(Zz, _y=y):
                return float(np.mean([_reg(Zz, _y[:, d], seed=seed)[0] for d in range(_y.shape[-1])]))
            s1 = _mr(Zs1); sd = _mr(Zsd); sh = _mr(Zsh)
            c1 = c2 = c3 = None
        else:
            yy = y.ravel()
            if kind == "reg":
                s1, c1 = _reg(Zs1, yy, seed); sd, c2 = _reg(Zsd, yy, seed); sh, c3 = _reg(Zsh, yy, seed)
            else:
                s1, c1 = _cls(Zs1, yy, seed); sd, c2 = _cls(Zsd, yy, seed); sh, c3 = _cls(Zsh, yy, seed)
        best = max(s1, sd, sh)
        rows.append(name); r_single.append(s1); r_delta.append(sd); r_hist.append(sh)
        marker_s = "★" if s1 == best else " "
        marker_d = "★" if sd == best else " "
        marker_h = "★" if sh == best else " "
        print(f"  {name:35s}  {s1:+7.3f}{marker_s} {sd:+7.3f}{marker_d} {sh:+7.3f}{marker_h}", flush=True)

    # figure
    x = np.arange(len(rows)); w = 0.28
    fig, ax = plt.subplots(figsize=(max(8, len(rows)*1.1 + 2), 5))
    ax.bar(x - w, r_single, w, label="single frame z_t",       color="#4c72b0", alpha=0.85)
    ax.bar(x,     r_delta,  w, label="delta z_t − z_{t−1}",    color="#dd8452", alpha=0.85)
    ax.bar(x + w, r_hist,   w, label="history [z_{t−1}; z_t]", color="#2ca02c", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(rows, rotation=30, ha="right", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("R²"); ax.set_ylim(-0.15, 1.05)
    ax.legend(fontsize=9)
    ax.set_title("LeWM Scene — Temporal-delta probe: does Δz encode velocity?\n"
                 "(★ = best among three representations)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"\n[fig] {out_path.name}")
    return dict(zip(rows, zip(r_single, r_delta, r_hist)))


# ══════════════════════════════════════════════════════════════════════════════
#  Study 2 — goal discriminability
# ══════════════════════════════════════════════════════════════════════════════
def study_goal_discriminability(model, device, ds_path, n_traj, T, out_path, seed=0):
    """
    On episodes where a state actually changes (drawer opens, button toggles, block moves),
    measure Spearman(||z_t − z_goal||, ground_truth_state_dist_t).
    """
    pix_traj, _, meta_traj = _load_trajectories(ds_path, n_traj, T, seed)
    Z_traj = _encode_traj_batch(model, pix_traj, device)  # (E, T, D)
    E = len(Z_traj)

    targets = [
        ("drawer_pos",  "privileged/drawer_pos",  0.05),
        ("window_pos",  "privileged/window_pos",  0.05),
        ("button_0",    "privileged/button_0_state", 0.3),
        ("block_dist",  None,                       0.05),   # ||block_pos - target||
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()

    all_results = {}
    for ax_i, (feat_name, key, change_thresh) in enumerate(targets):
        ax = axes[ax_i]

        # build per-episode state distance series
        if key is not None:
            arr = meta_traj.get(key)
            if arr is None:
                ax.set_visible(False); continue
            if arr.ndim == 3: arr = arr[:, :, 0]   # (E, T)
            state_series = arr
        else:
            # block dist to goal
            bp = meta_traj.get("privileged/block_0_pos")
            tp = meta_traj.get("privileged/target_block_pos")
            if bp is None or tp is None:
                ax.set_visible(False); continue
            state_series = np.linalg.norm(bp - tp, axis=-1)  # (E, T)

        # filter episodes where state actually changes
        state_range = state_series.max(axis=1) - state_series.min(axis=1)   # (E,)
        active = np.where(state_range > change_thresh)[0]
        print(f"  [{feat_name}] {len(active)}/{E} episodes with Δstate > {change_thresh}", flush=True)
        if len(active) < 3:
            ax.text(0.5, 0.5, f"only {len(active)} active episodes\n(threshold={change_thresh})",
                    transform=ax.transAxes, ha="center", va="center")
            ax.set_title(feat_name); continue

        # compute latent distance to "goal" = last frame of each episode
        spearman_vals = []
        median_latent_norm, median_state_norm = [], []
        for e in active:
            z_goal = Z_traj[e, -1]
            lat_dist = np.linalg.norm(Z_traj[e] - z_goal, axis=-1)      # (T,)
            st_dist  = np.abs(state_series[e] - state_series[e, -1])     # (T,)
            if st_dist.std() < 1e-6: continue
            rho = float(spearmanr(lat_dist, st_dist).statistic)
            spearman_vals.append(rho)
            # normalise for overlay plot
            median_latent_norm.append(lat_dist / (lat_dist[0] + 1e-8))
            median_state_norm.append(st_dist / (st_dist[0] + 1e-8))

        all_results[feat_name] = spearman_vals
        mean_rho = float(np.mean(spearman_vals))
        print(f"    Spearman: mean={mean_rho:.3f}  median={np.median(spearman_vals):.3f}  "
              f"n={len(spearman_vals)}", flush=True)

        t_ax = np.linspace(0, 1, T)
        # median curves
        if median_latent_norm:
            med_lat = np.median(np.stack(median_latent_norm), axis=0)
            med_st  = np.median(np.stack(median_state_norm),  axis=0)
            ax2 = ax.twinx()
            ax2.plot(t_ax, med_st,  color="#dd8452", lw=1.5, linestyle="--", alpha=0.7,
                     label="state dist (right)")
            ax2.set_ylabel("Normalised state dist", color="#dd8452", fontsize=8)
            ax.plot(t_ax, med_lat, color="#4c72b0", lw=2, label="||z_t − z_goal||")
            ax.set_ylabel("||z_t − z_goal|| / ||z_0 − z_goal||", color="#4c72b0", fontsize=8)

        ax.set_title(f"{feat_name}  |  Spearman={mean_rho:.3f}  (n={len(spearman_vals)})", fontsize=9)
        ax.set_xlabel("Normalised timestep")

    fig.suptitle("LeWM Scene — Goal discriminability: Spearman(||z_t−z_g||, state_dist)\n"
                 "higher = cost function better reflects true task progress", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return all_results


# ══════════════════════════════════════════════════════════════════════════════
#  Study 3 — probe weight orthogonality
# ══════════════════════════════════════════════════════════════════════════════
def study_probe_orthogonality(Z: np.ndarray, meta: dict, out_path: Path, seed=0):
    """
    Fit ridge/logistic probes for each feature, collect weight vectors,
    compute pairwise cosine similarity → heatmap.
    High similarity = features share latent dims = interference / entanglement.
    """
    Zs, _ = _scale(Z)

    probe_targets = {}
    def _add(name, y, kind):
        y = np.array(y, dtype=np.float32)
        probe_targets[name] = (y.ravel() if y.ndim <= 1 or y.shape[-1] == 1 else y, kind)

    if "privileged/drawer_pos"    in meta: _add("drawer_pos",    meta["privileged/drawer_pos"], "reg")
    if "privileged/window_pos"    in meta: _add("window_pos",    meta["privileged/window_pos"], "reg")
    if "privileged/block_0_pos"   in meta: _add("block_pos_3D",  meta["privileged/block_0_pos"], "reg_multi")
    if "proprio/effector_pos"     in meta: _add("effector_pos_3D", meta["proprio/effector_pos"], "reg_multi")
    if "privileged/button_0_state" in meta:
        _add("button_0", (meta["privileged/button_0_state"].ravel() > 0.5).astype(int), "cls")
    if "privileged/button_1_state" in meta:
        _add("button_1", (meta["privileged/button_1_state"].ravel() > 0.5).astype(int), "cls")
    if "proprio/gripper_vel"      in meta: _add("gripper_vel",   meta["proprio/gripper_vel"],  "reg")
    if "proprio/joint_vel"        in meta: _add("joint_vel_6D",  meta["proprio/joint_vel"],    "reg_multi")
    if "privileged/block_0_pos"   in meta and "privileged/target_block_pos" in meta:
        dist = np.linalg.norm(meta["privileged/block_0_pos"] - meta["privileged/target_block_pos"], axis=-1)
        _add("block_goal_dist", dist, "reg")

    coef_vecs = {}
    for name, (y, kind) in probe_targets.items():
        if kind == "reg_multi":
            coef_sum = np.zeros(Z.shape[1])
            for d in range(y.shape[-1]):
                _, c = _reg(Zs, y[:, d], seed=seed)
                if c is not None: coef_sum += c**2
            coef_vecs[name] = np.sqrt(coef_sum / y.shape[-1])
        elif kind == "reg":
            _, c = _reg(Zs, y, seed=seed)
            if c is not None: coef_vecs[name] = c
        else:
            _, c = _cls(Zs, y, seed=seed)
            if c is not None: coef_vecs[name] = c

    names = list(coef_vecs.keys())
    n = len(names)
    cos_mat = np.zeros((n, n))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            wi, wj = coef_vecs[ni], coef_vecs[nj]
            cos_mat[i, j] = float(np.dot(wi, wj) / (np.linalg.norm(wi) * np.linalg.norm(wj) + 1e-10))

    print(f"\n  Probe weight cosine similarities (|>0.3 = shared dims):")
    for i, ni in enumerate(names):
        for j, nj in enumerate(names[i+1:], start=i+1):
            cs = cos_mat[i, j]
            if abs(cs) > 0.25:
                print(f"    {ni:25s} vs {nj:25s}  cos={cs:+.3f}")

    fig, ax = plt.subplots(figsize=(max(8, n * 0.85), max(7, n * 0.85)))
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cos_mat[i,j]:+.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(cos_mat[i,j]) < 0.6 else "white")
    ax.set_title("LeWM Scene — Probe weight cosine similarity\n"
                 "(|>0.3| = features share latent dims; diagonal = 1.0)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return cos_mat, names


# ══════════════════════════════════════════════════════════════════════════════
#  Study 4 — action sensitivity
# ══════════════════════════════════════════════════════════════════════════════
def study_action_sensitivity(model, device, Z_frames: np.ndarray, out_path: Path,
                              n_states=200, eps=0.1, seed=0):
    """
    For n_states sampled latent states, perturb each raw action dim by ±eps and
    measure the resulting ||Δz|| from the one-step predictor.
    action dims: 0=ee_x, 1=ee_y, 2=ee_z, 3=wrist, 4=gripper
    """
    import torch

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z_frames), size=min(n_states, len(Z_frames)), replace=False)
    Z_sub = Z_frames[idx]                                              # (S, D)
    S, D = Z_sub.shape
    action_input_dim = model.action_input_dim                          # 25
    raw_dim = 5                                                        # per-step action dim
    frameskip = action_input_dim // raw_dim                            # 5

    # baseline: zero action
    a_base = torch.zeros(S, 1, action_input_dim, device=device)
    z0 = torch.from_numpy(Z_sub).float().to(device)

    with torch.no_grad():
        traj_base = model.rollout_latent(z0, a_base)                  # (S, 2, D)
    z_base_next = traj_base[:, 1].cpu().numpy()                       # (S, D)

    raw_action_names = ["ee_x", "ee_y", "ee_z", "wrist", "gripper"]
    sensitivities = np.zeros((S, raw_dim))   # per-state per-dim sensitivity

    print(f"  computing action Jacobian ({S} states × {raw_dim} dims × 2 perturbations)...",
          flush=True)
    for d in range(raw_dim):
        # perturb all frameskip copies of this raw dim
        delta = np.zeros(action_input_dim, dtype=np.float32)
        for fs in range(frameskip):
            delta[fs * raw_dim + d] = eps

        a_pos = a_base.clone(); a_pos[:, 0] += torch.from_numpy(delta).to(device)
        a_neg = a_base.clone(); a_neg[:, 0] -= torch.from_numpy(delta).to(device)

        with torch.no_grad():
            z_pos = model.rollout_latent(z0, a_pos)[:, 1].cpu().numpy()
            z_neg = model.rollout_latent(z0, a_neg)[:, 1].cpu().numpy()

        # central difference
        sensitivities[:, d] = np.linalg.norm(z_pos - z_neg, axis=-1) / (2 * eps)

    mean_sens = sensitivities.mean(axis=0)
    std_sens  = sensitivities.std(axis=0)
    print(f"\n  Action sensitivity (mean ||Δz||/||Δa||):")
    for d, name in enumerate(raw_action_names):
        print(f"    {name:10s}  {mean_sens[d]:.4f} ± {std_sens[d]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.bar(raw_action_names, mean_sens, color="#4c72b0", yerr=std_sens,
           capsize=5, alpha=0.85)
    ax.set_ylabel("Mean ||Δz|| / ||Δa||  (ε-normalised)")
    ax.set_title(f"Action sensitivity — mean over {S} states\n"
                 f"(higher = action dim has larger effect on next latent)")

    ax2 = axes[1]
    ax2.violinplot(sensitivities, positions=range(raw_dim), showmedians=True)
    ax2.set_xticks(range(raw_dim)); ax2.set_xticklabels(raw_action_names)
    ax2.set_ylabel("||Δz|| / ||Δa||")
    ax2.set_title("Per-state distribution of action sensitivity")

    # ratio: max/min sensitivity (tells us how differentiated the model is across actions)
    ratio = mean_sens.max() / (mean_sens.min() + 1e-8)
    print(f"\n  max/min sensitivity ratio: {ratio:.2f}x  "
          f"({'good differentiation' if ratio > 2 else 'action dims barely distinguished'})")

    fig.suptitle(f"LeWM Scene — Action sensitivity (Jacobian, ε={eps})\n"
                 f"max/min ratio={ratio:.2f}×", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return mean_sens, raw_action_names, ratio


# ══════════════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",     required=True)
    ap.add_argument("--dataset",  required=True)
    ap.add_argument("--n-pairs",  type=int, default=3000)
    ap.add_argument("--n-traj",   type=int, default=120)
    ap.add_argument("--traj-len", type=int, default=80)
    ap.add_argument("--n-states", type=int, default=200,
                    help="states to use for action sensitivity Jacobian")
    ap.add_argument("--out-dir",  default="../probe_outputs/scene_lewm")
    ap.add_argument("--seed",     type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = args.dataset if os.path.isabs(args.dataset) else str(Path.cwd() / args.dataset)

    model, device = load_model(args.ckpt)

    # ── Study 1: temporal delta probes ───────────────────────────────────────
    print("\n══ Study 1: Temporal delta probes ══════════════════════════════════")
    delta_results = study_delta_probes(
        model, device, ds_path, args.n_pairs,
        out_dir / "fig_12_delta_probes.png", seed=args.seed)

    # ── Study 2: goal discriminability ───────────────────────────────────────
    print("\n══ Study 2: Goal discriminability ═══════════════════════════════════")
    disc_results = study_goal_discriminability(
        model, device, ds_path, args.n_traj, args.traj_len,
        out_dir / "fig_13_goal_discriminability.png", seed=args.seed)

    # ── for studies 3+4 we need a large batch of single frames ───────────────
    print("\n── loading single frames for studies 3+4 ───────────────────────────")
    import stable_worldmodel as swm
    avail = _available_keys(ds_path)
    keys  = [k for k in _FRAME_KEYS if k in avail]
    ds = swm.data.load_dataset(ds_path, transform=None, num_steps=1, frameskip=1,
                                keys_to_load=["pixels"] + keys)
    rng = np.random.default_rng(args.seed)
    idxs = np.sort(rng.choice(len(ds), size=min(3000, len(ds)), replace=False))
    pix_list, meta = [], {k: [] for k in keys}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in idxs:
            row = ds[i]
            pix_list.append(np.array(row["pixels"])[0])
            for k in keys:
                v = row.get(k)
                if v is not None:
                    meta[k].append(np.array(v)[0])
    pixels = np.stack(pix_list)
    meta = {k: np.stack(v) for k, v in meta.items() if v}
    Z = encode_frames(model, pixels, device)

    # ── Study 3: probe weight orthogonality ──────────────────────────────────
    print("\n══ Study 3: Probe weight orthogonality ══════════════════════════════")
    cos_mat, feat_names = study_probe_orthogonality(
        Z, meta, out_dir / "fig_14_probe_orthogonality.png", seed=args.seed)

    # ── Study 4: action sensitivity ──────────────────────────────────────────
    print("\n══ Study 4: Action sensitivity ══════════════════════════════════════")
    mean_sens, action_names, ratio = study_action_sensitivity(
        model, device, Z, out_dir / "fig_15_action_sensitivity.png",
        n_states=args.n_states, seed=args.seed)

    # ── save numeric summary ─────────────────────────────────────────────────
    np.savez(str(out_dir / "ext2_results.npz"),
             action_names=np.array(action_names),
             mean_sensitivity=mean_sens,
             action_ratio=ratio)
    print(f"\n[done] all figures → {out_dir}/")


if __name__ == "__main__":
    main()
