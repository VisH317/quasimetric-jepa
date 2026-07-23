"""
scene_probes_ext.py — Extended interpretability for LeWM Scene.

Analyses
--------
  fig_06_goal_distance.png      — ||z_t − z_goal|| along oracle episodes; monotonicity test
  fig_07_subtask_pca.png        — PCA coloured by proximity-derived active skill
  fig_08_dead_dims.png          — per-dim variance spectrum + functional importance
  fig_09_probe_pca_align.png    — heatmap: which PCA dims each probe uses (ridge in PCA space)
  fig_10_perstate_probes.png    — per-state-regime probe breakdown (drawer open vs closed)
  fig_11_interpolation.png      — linear z-interpolation → decoded state fidelity

Usage (run from trainer/):
    python ../interp/scene_probes_ext.py \
        --ckpt checkpoints/lewm_full/lewm_scene_final_best.pt \
        --dataset /abs/path/to/scene_train_500.lance \
        --n 3000 --n-traj 40 --traj-len 60 \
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
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent / "trainer"))

# re-use helpers from scene_probes
sys.path.insert(0, str(Path(__file__).parent))
from scene_probes import (
    load_model, load_frames, load_episode_trajectories,
    encode_frames, encode_trajectories, get_transform,
    build_features, _available_keys,
)


# ══════════════════════════════════════════════════════════════════════════════
#  helpers
# ══════════════════════════════════════════════════════════════════════════════
def _probe_reg_full(Z, y, alphas=(0.01, 0.1, 1.0, 10., 100.), seed=0):
    """Returns (score, coef_vector) in the *original* Z space."""
    X_tr, X_te, y_tr, y_te = train_test_split(Z, y, test_size=0.25, random_state=seed)
    m = RidgeCV(alphas=list(alphas)).fit(X_tr, y_tr)
    score = r2_score(y_te, m.predict(X_te))
    return float(score), m.coef_                              # coef shape (D,)


def _probe_cls_full(Z, y, seed=0):
    if len(np.unique(y)) < 2:
        return float("nan"), None
    X_tr, X_te, y_tr, y_te = train_test_split(
        Z, y, test_size=0.25, random_state=seed, stratify=y)
    m = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_te, prob)), m.coef_[0]       # coef shape (D,)


def _load_extra_keys():
    return [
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
        "privileged/drawer_handle_pos",
        "privileged/window_handle_pos",
        "privileged/button_0_pos",
        "privileged/button_1_pos",
        "proprio/effector_pos",
        "proprio/effector_yaw",
        "proprio/gripper_contact",
        "proprio/gripper_vel",
        "proprio/joint_vel",
        "action",
    ]


def infer_active_skill(meta: dict) -> np.ndarray:
    """Heuristic: active skill = which object effector is closest to.
       Returns (N,) string array with values in {cube, drawer, window, button}.
    """
    eff = meta.get("proprio/effector_pos")           # (N, 3)
    if eff is None:
        return np.array(["unknown"] * len(next(iter(meta.values()))))

    def dist(key):
        v = meta.get(key)
        if v is None:
            return np.full(len(eff), np.inf)
        v3 = v if v.shape[-1] == 3 else np.concatenate([v, np.zeros((len(v), 3 - v.shape[-1]))], axis=-1)
        return np.linalg.norm(eff - v3, axis=-1)

    d_cube   = dist("privileged/block_0_pos")
    d_drawer = dist("privileged/drawer_handle_pos")
    d_window = dist("privileged/window_handle_pos")
    d_btn0   = dist("privileged/button_0_pos")
    d_btn1   = dist("privileged/button_1_pos")
    d_button = np.minimum(d_btn0, d_btn1)

    stack = np.stack([d_cube, d_drawer, d_window, d_button], axis=1)
    names = np.array(["cube", "drawer", "window", "button"])
    return names[np.argmin(stack, axis=1)]


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 1 — goal-reaching monotonicity
# ══════════════════════════════════════════════════════════════════════════════
def analysis_goal_distance(Z_traj: np.ndarray, out_path: Path):
    """
    For each episode, set z_goal = z[-1].
    Compute d_t = ||z_t - z_goal|| and check what fraction of steps have d_t decreasing.
    """
    E, T, D = Z_traj.shape
    mono_fracs, all_curves = [], []

    for e in range(E):
        z_goal = Z_traj[e, -1]
        dists = np.linalg.norm(Z_traj[e] - z_goal, axis=-1)    # (T,)
        # normalise to [0,1]
        dists_norm = dists / (dists[0] + 1e-8)
        all_curves.append(dists_norm)
        mono = np.mean(np.diff(dists) < 0)                     # frac steps decreasing
        mono_fracs.append(mono)

    mono_arr = np.array(mono_fracs)
    print(f"[goal-dist] monotonicity (frac steps decreasing): "
          f"mean={mono_arr.mean():.3f}  median={np.median(mono_arr):.3f}  "
          f">0.5: {(mono_arr>0.5).mean()*100:.0f}% of episodes")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    t_axis = np.linspace(0, 1, T)
    for curve in all_curves:
        ax.plot(t_axis, curve, alpha=0.3, lw=0.8, color="#4c72b0")
    med_curve = np.median(np.stack(all_curves), axis=0)
    ax.plot(t_axis, med_curve, color="crimson", lw=2, label="median")
    ax.axhline(1.0, color="gray", lw=0.8, linestyle="--")
    ax.set_xlabel("Normalised timestep"); ax.set_ylabel("||z_t − z_goal|| / ||z_0 − z_goal||")
    ax.set_title(f"Goal distance curves (n={E} episodes)")
    ax.legend()

    ax2 = axes[1]
    ax2.hist(mono_arr, bins=20, color="#4c72b0", edgecolor="white")
    ax2.axvline(0.5, color="crimson", lw=1.5, linestyle="--", label="random baseline")
    ax2.axvline(mono_arr.mean(), color="orange", lw=1.5, label=f"mean={mono_arr.mean():.2f}")
    ax2.set_xlabel("Fraction of steps with decreasing goal distance")
    ax2.set_ylabel("# episodes")
    ax2.set_title("Goal-distance monotonicity distribution")
    ax2.legend()

    fig.suptitle("LeWM Scene — Goal-reaching monotonicity", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return float(mono_arr.mean())


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 2 — subtask PCA
# ══════════════════════════════════════════════════════════════════════════════
def analysis_subtask_pca(Z: np.ndarray, meta: dict, pca2, out_path: Path):
    """PCA scatter coloured by inferred active skill."""
    skills = infer_active_skill(meta)
    unique = sorted(set(skills))
    palette = {"cube": "#e377c2", "drawer": "#2ca02c", "window": "#1f77b4", "button": "#ff7f0e",
               "unknown": "#888888"}
    pts = pca2.transform(StandardScaler().fit_transform(Z))     # (N, 2)

    fig, ax = plt.subplots(figsize=(8, 7))
    for sk in unique:
        mask = skills == sk
        ax.scatter(pts[mask, 0], pts[mask, 1], s=8, alpha=0.45,
                   color=palette.get(sk, "gray"), label=f"{sk} (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(markerscale=3, fontsize=9)
    ax.set_title("LeWM Scene — PCA coloured by inferred active skill\n(proximity of effector to each object)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")

    # quantify cluster separation: inter/intra ratio
    for sk in unique:
        m = skills == sk
        if m.sum() < 2:
            continue
        intra = np.mean(np.std(pts[m], axis=0))
        print(f"  [{sk}] n={m.sum():4d}  intra_std={intra:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 3 — dead dimensions
# ══════════════════════════════════════════════════════════════════════════════
def analysis_dead_dims(Z: np.ndarray, probe_coefs: dict[str, np.ndarray],
                       out_path: Path, dead_thresh: float = 0.1):
    """
    per-dim std (variance-dead dims) vs per-dim functional importance (probe-dead dims).
    probe_coefs: {feature_name: coef_vector (D,)}
    """
    D = Z.shape[1]
    dim_std  = Z.std(axis=0)                                   # (D,)
    # functional importance = RMS of probe weights across all features per dim
    if probe_coefs:
        coef_mat = np.stack(list(probe_coefs.values()))        # (F, D)
        func_imp = np.sqrt(np.mean(coef_mat ** 2, axis=0))    # (D,)
        func_imp = func_imp / (func_imp.max() + 1e-8)         # normalise
    else:
        func_imp = np.ones(D)

    n_var_dead  = int((dim_std < dead_thresh).sum())
    n_func_dead = int((func_imp < 0.05).sum())
    n_both_dead = int(((dim_std < dead_thresh) & (func_imp < 0.05)).sum())
    print(f"[dead-dims] variance-dead (<{dead_thresh} std):  {n_var_dead}/{D}  ({n_var_dead/D*100:.0f}%)")
    print(f"[dead-dims] function-dead (<5% imp):             {n_func_dead}/{D}  ({n_func_dead/D*100:.0f}%)")
    print(f"[dead-dims] both dead:                           {n_both_dead}/{D}  ({n_both_dead/D*100:.0f}%)")

    sort_idx = np.argsort(dim_std)[::-1]     # high→low variance order
    dim_std_sorted  = dim_std[sort_idx]
    func_imp_sorted = func_imp[sort_idx]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    ax.bar(range(D), dim_std_sorted, width=1.0, color="#4c72b0", alpha=0.8)
    ax.axhline(dead_thresh, color="crimson", lw=1.5, linestyle="--",
               label=f"dead threshold ({dead_thresh})")
    ax.set_xlabel("Dimension (sorted by variance)")
    ax.set_ylabel("Std")
    ax.set_title(f"Per-dim variance spectrum\n({n_var_dead}/{D} dead)")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2.bar(range(D), func_imp_sorted, width=1.0, color="#dd8452", alpha=0.8)
    ax2.axhline(0.05, color="crimson", lw=1.5, linestyle="--", label="5% importance")
    ax2.set_xlabel("Dimension (sorted by variance)")
    ax2.set_ylabel("Normalised functional importance")
    ax2.set_title(f"Per-dim functional importance\n(RMS probe weights, {n_func_dead}/{D} low)")
    ax2.legend(fontsize=8)

    ax3 = axes[2]
    ax3.scatter(dim_std, func_imp, alpha=0.4, s=15, color="#2ca02c")
    ax3.axvline(dead_thresh, color="crimson", lw=1, linestyle="--", label=f"var<{dead_thresh}")
    ax3.axhline(0.05, color="orange",  lw=1, linestyle="--", label="imp<5%")
    ax3.set_xlabel("Dim std (variance)"); ax3.set_ylabel("Normalised functional importance")
    ax3.set_title("Variance vs functional importance\nper latent dim")
    ax3.legend(fontsize=8)
    # highlight quad counts
    q_tl = int(((dim_std < dead_thresh) & (func_imp >= 0.05)).sum())
    q_br = int(((dim_std >= dead_thresh) & (func_imp < 0.05)).sum())
    q_tr = int(((dim_std >= dead_thresh) & (func_imp >= 0.05)).sum())
    q_bl = n_both_dead
    ax3.text(0.02, 0.98, f"var-dead+func-live: {q_tl}", transform=ax3.transAxes,
             va="top", fontsize=7, color="blue")
    ax3.text(0.5, 0.02, f"var-live+func-dead: {q_br}", transform=ax3.transAxes,
             va="bottom", fontsize=7, color="purple")
    ax3.text(0.02, 0.02, f"both dead: {q_bl}", transform=ax3.transAxes,
             va="bottom", fontsize=7, color="red")
    ax3.text(0.6, 0.98, f"both live: {q_tr}", transform=ax3.transAxes,
             va="top", fontsize=7, color="green")

    fig.suptitle("LeWM Scene — Dead dimension analysis", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return {"var_dead": n_var_dead, "func_dead": n_func_dead, "both_dead": n_both_dead,
            "dim_std": dim_std, "func_imp": func_imp}


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 4 — probe-PCA alignment heatmap
# ══════════════════════════════════════════════════════════════════════════════
def analysis_probe_pca_align(Z: np.ndarray, probe_coefs: dict[str, np.ndarray],
                              out_path: Path, n_pcs: int = 40):
    """
    Fit ridge in full PCA space → weight per PC → heatmap (features × PCA components).
    Shows whether each feature's probe weight concentrates on high-variance (low-rank)
    or low-variance (high-rank) PCA components.
    Also computes 'centroid' = energy-weighted average PC rank.
    """
    scaler = StandardScaler()
    Zs = scaler.fit_transform(Z)
    pca_full = PCA(n_components=192, random_state=0).fit(Zs)
    Z_pca = pca_full.transform(Zs)                            # (N, 192)
    ev = pca_full.explained_variance_ratio_                   # (192,)

    feat_names, weight_mats, centroids = [], [], []
    for name, coef in probe_coefs.items():
        # project probe weights into PCA basis
        # coef is in original space (D,); project: w_pca = V @ coef
        w_pca = pca_full.components_ @ coef                  # (192,)  — V @ w_orig
        energy = w_pca ** 2
        energy_norm = energy / (energy.sum() + 1e-10)
        centroid = float(np.sum(energy_norm * np.arange(192)))
        feat_names.append(name); weight_mats.append(energy_norm); centroids.append(centroid)
        print(f"  {name:30s}  centroid_PC={centroid:.1f}  "
              f"top_PC={int(np.argmax(energy))}")

    weight_arr = np.stack(weight_mats)[:, :n_pcs]            # (F, n_pcs)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8),
                              gridspec_kw={"height_ratios": [1, 4]})

    # top: PCA variance bar
    ax0 = axes[0]
    ax0.bar(range(n_pcs), ev[:n_pcs] * 100, color="#4c72b0", width=1.0, alpha=0.8)
    ax0.set_ylabel("Var %"); ax0.set_xlim(-0.5, n_pcs - 0.5)
    ax0.set_title(f"Top-{n_pcs} PCA components variance spectrum")
    ax0.tick_params(labelbottom=False)

    # bottom: heatmap
    ax1 = axes[1]
    im = ax1.imshow(weight_arr, aspect="auto", cmap="hot",
                    extent=[-0.5, n_pcs - 0.5, len(feat_names) - 0.5, -0.5])
    plt.colorbar(im, ax=ax1, label="Normalised energy")
    ax1.set_yticks(range(len(feat_names))); ax1.set_yticklabels(feat_names, fontsize=8)
    ax1.set_xlabel("PCA component rank (0 = highest variance)")
    ax1.set_title("Probe weight energy per PCA component\n(hot = probe uses this PCA direction)")
    # centroid markers
    for i, c in enumerate(centroids):
        if c < n_pcs:
            ax1.plot(c, i, marker="|", color="cyan", ms=10, mew=2)

    fig.suptitle("LeWM Scene — Probe–PCA alignment\n"
                 "(| = energy centroid; task signal in low-rank = well-structured)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")
    return dict(zip(feat_names, centroids))


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 5 — per-state-regime probe breakdown
# ══════════════════════════════════════════════════════════════════════════════
def analysis_perstate_probes(Z: np.ndarray, meta: dict, out_path: Path, seed: int = 0):
    """
    Split frames by drawer state (closed ≤0.05 / partially open / open >0.15).
    Re-run position + velocity probes in each regime and compare R².
    """
    dp = meta.get("privileged/drawer_pos")
    if dp is None:
        print("  [skip] drawer_pos not found"); return

    dp = dp.ravel()
    regimes = {
        "drawer closed  (≤0.05)":  dp <= 0.05,
        "drawer partial (0.05–0.15)": (dp > 0.05) & (dp <= 0.15),
        "drawer open    (>0.15)":  dp > 0.15,
    }

    probe_targets = {
        "block_pos_3D":    ("privileged/block_0_pos",  "reg"),
        "effector_pos_3D": ("proprio/effector_pos",    "reg"),
        "drawer_pos":      ("privileged/drawer_pos",   "reg"),
        "window_pos":      ("privileged/window_pos",   "reg"),
        "block_dist_goal": (None, "reg"),               # computed below
        "drawer_vel":      ("privileged/drawer_vel",   "reg"),
    }

    reg_names = list(regimes.keys())
    feat_names = list(probe_targets.keys())
    result_mat = np.full((len(feat_names), len(reg_names)), np.nan)

    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)

    for ri, (rname, mask) in enumerate(regimes.items()):
        n = mask.sum()
        if n < 50:
            print(f"  [{rname}] only {n} samples — skip"); continue
        print(f"  [{rname}] n={n}")
        Zr = Zs[mask]
        for fi, (fname, (key, kind)) in enumerate(probe_targets.items()):
            if fname == "block_dist_goal":
                bp = meta.get("privileged/block_0_pos")
                tp = meta.get("privileged/target_block_pos")
                if bp is None or tp is None: continue
                y = np.linalg.norm(bp - tp, axis=-1)[mask]
            else:
                arr = meta.get(key)
                if arr is None: continue
                y = arr[mask]
                if y.ndim > 1:
                    y = y.mean(axis=-1) if y.shape[-1] > 1 else y.ravel()
                else:
                    y = y.ravel()
            if len(np.unique(y)) < 3: continue
            score, _ = _probe_reg_full(Zr, y, seed=seed)
            result_mat[fi, ri] = score
            print(f"    {fname:20s}  R²={score:+.3f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(feat_names))
    width = 0.25
    colors = ["#4c72b0", "#dd8452", "#2ca02c"]
    for ri, (rname, color) in enumerate(zip(reg_names, colors)):
        vals = result_mat[:, ri]
        bars = ax.bar(x + ri * width, vals, width, label=rname, color=color, alpha=0.85)
    ax.set_xticks(x + width); ax.set_xticklabels(feat_names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("R²"); ax.axhline(0, color="black", lw=0.8)
    ax.legend(fontsize=8); ax.set_ylim(-0.2, 1.05)
    ax.set_title("LeWM Scene — Probe R² by drawer state regime")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  Analysis 6 — latent interpolation fidelity
# ══════════════════════════════════════════════════════════════════════════════
def analysis_interpolation(Z_traj: np.ndarray, meta_traj: dict,
                            probe_coefs: dict, scaler, out_path: Path,
                            n_pairs: int = 10, n_interp: int = 20):
    """
    For n_pairs (start, end) sampled from episodes, linearly interpolate z in
    latent space and decode object positions via the probe. Check if decoded
    position moves smoothly from start to end state.
    """
    E, T, D = Z_traj.shape
    rng = np.random.default_rng(42)
    ep_idxs = rng.choice(E, size=min(n_pairs, E), replace=False)

    key_dp = "privileged/drawer_pos"
    dp_traj = meta_traj.get(key_dp)   # (E, T, 1) or (E, T)
    if dp_traj is None:
        print("  [skip interpolation] drawer_pos not in traj meta"); return
    if dp_traj.ndim == 3:
        dp_traj = dp_traj[:, :, 0]    # (E, T)

    w_dp = probe_coefs.get("drawer_pos")
    if w_dp is None:
        print("  [skip interpolation] no drawer_pos probe coef"); return

    fig, axes = plt.subplots(2, 5, figsize=(15, 6)) if n_pairs >= 10 else \
                plt.subplots(1, n_pairs, figsize=(3 * n_pairs, 4))
    axes = np.array(axes).ravel()

    t_interp = np.linspace(0, 1, n_interp)
    for i, ei in enumerate(ep_idxs[:len(axes)]):
        z_start = Z_traj[ei, 0]    # (D,)
        z_end   = Z_traj[ei, -1]   # (D,)

        # linear interpolation in latent space
        z_path = np.stack([(1 - t) * z_start + t * z_end for t in t_interp])  # (n_interp, D)
        z_path_scaled = scaler.transform(z_path)

        # decode drawer_pos via probe
        pred_dp = z_path_scaled @ w_dp + 0.0   # linear probe decode
        pred_dp = (pred_dp - pred_dp[0]) / (np.ptp(pred_dp) + 1e-8)   # norm to [0,1]

        # GT drawer_pos at start and end
        dp_start = float(dp_traj[ei, 0])
        dp_end   = float(dp_traj[ei, -1])
        gt_range = abs(dp_end - dp_start)

        ax = axes[i]
        ax.plot(t_interp, pred_dp, color="#4c72b0", lw=2, label="interp decode")
        ax.axhline(0, color="green", lw=1, linestyle="--", label="start")
        ax.axhline(1, color="red",   lw=1, linestyle="--", label="end")
        ax.set_title(f"ep{ei}: Δdrawer={gt_range:.2f}", fontsize=8)
        ax.set_xlabel("t"); ax.set_ylim(-0.2, 1.2)
        if i == 0: ax.set_ylabel("decoded drawer_pos\n(normalised)"); ax.legend(fontsize=6)

    fig.suptitle("LeWM Scene — Latent linear interpolation → decoded drawer_pos\n"
                 "(smooth monotone = good linear geometry)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[fig] {out_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",     required=True)
    ap.add_argument("--dataset",  required=True)
    ap.add_argument("--n",        type=int, default=3000)
    ap.add_argument("--n-traj",   type=int, default=40)
    ap.add_argument("--traj-len", type=int, default=60)
    ap.add_argument("--out-dir",  default="../probe_outputs/scene_lewm")
    ap.add_argument("--seed",     type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = args.dataset if os.path.isabs(args.dataset) else str(Path.cwd() / args.dataset)

    # ── load ──────────────────────────────────────────────────────────────────
    model, device = load_model(args.ckpt)

    print("\n── single-frame data ────────────────────────────────────────────────")
    avail = _available_keys(ds_path)
    extra = [k for k in _load_extra_keys() if k in avail]
    import stable_worldmodel as swm
    ds = swm.data.load_dataset(ds_path, transform=None, num_steps=1, frameskip=1,
                                keys_to_load=["pixels"] + extra)
    total = len(ds)
    rng = np.random.default_rng(args.seed)
    idxs = np.sort(rng.choice(total, size=min(args.n, total), replace=False))
    pixels_list, meta = [], {k: [] for k in extra}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in idxs:
            row = ds[i]
            pixels_list.append(np.array(row["pixels"])[0])
            for k in extra:
                v = row.get(k)
                if v is not None:
                    meta[k].append(np.array(v)[0])
    pixels = np.stack(pixels_list)
    meta = {k: np.stack(v) for k, v in meta.items() if v}
    print(f"[data] {len(pixels)} frames")

    Z = encode_frames(model, pixels, device)
    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)

    # ── fit all probes + collect coef vectors ─────────────────────────────────
    print("\n── fitting probes (collecting coef vectors) ─────────────────────────")
    feats = build_features(meta)
    probe_coefs: dict[str, np.ndarray] = {}
    probe_results = []
    for name, y, kind in feats:
        if y.ndim > 1 and y.shape[-1] > 1:
            scores = []
            coef_sum = np.zeros(Z.shape[1])
            for d in range(y.shape[-1]):
                sc, coef = _probe_reg_full(Zs, y[:, d], seed=args.seed)
                scores.append(sc); coef_sum += coef ** 2
            score = float(np.mean(scores))
            coef_vec = np.sqrt(coef_sum / y.shape[-1])
        elif kind == "reg":
            score, coef_vec = _probe_reg_full(Zs, y.ravel(), seed=args.seed)
        else:
            score, coef_vec = _probe_cls_full(Zs, y.ravel(), seed=args.seed)
        if coef_vec is not None:
            probe_coefs[name] = coef_vec
        probe_results.append((name, score, kind))
        metric = "R²" if kind == "reg" else "AUC"
        print(f"  {name:30s} {metric}={score:+.3f}")

    # ── PCA (2-component) for scatter plots ───────────────────────────────────
    pca2 = PCA(n_components=2, random_state=0).fit(Zs)

    # ── run analyses ──────────────────────────────────────────────────────────
    print("\n── analysis 2: subtask PCA ─────────────────────────────────────────")
    analysis_subtask_pca(Z, meta, pca2, out_dir / "fig_07_subtask_pca.png")

    print("\n── analysis 3: dead dims ───────────────────────────────────────────")
    dead_info = analysis_dead_dims(Z, probe_coefs, out_dir / "fig_08_dead_dims.png")

    print("\n── analysis 4: probe-PCA alignment ─────────────────────────────────")
    centroids = analysis_probe_pca_align(Z, probe_coefs, out_dir / "fig_09_probe_pca_align.png")

    print("\n── analysis 5: per-state probes ────────────────────────────────────")
    analysis_perstate_probes(Z, meta, out_dir / "fig_10_perstate_probes.png", seed=args.seed)

    # ── trajectory data for goal-distance + interpolation ─────────────────────
    print("\n── loading trajectory data ─────────────────────────────────────────")
    pix_traj, act_traj, meta_traj = load_episode_trajectories(
        ds_path, args.n_traj, args.traj_len, seed=args.seed)
    Z_traj = encode_trajectories(model, pix_traj, device)

    print("\n── analysis 1: goal-reaching monotonicity ──────────────────────────")
    mono_mean = analysis_goal_distance(Z_traj, out_dir / "fig_06_goal_distance.png")

    print("\n── analysis 6: interpolation fidelity ──────────────────────────────")
    analysis_interpolation(Z_traj, meta_traj, probe_coefs, scaler,
                           out_dir / "fig_11_interpolation.png",
                           n_pairs=10, n_interp=20)

    # ── save numeric results for doc ──────────────────────────────────────────
    results_path = out_dir / "ext_results.npz"
    np.savez(str(results_path),
             probe_names=np.array([r[0] for r in probe_results]),
             probe_scores=np.array([r[1] for r in probe_results]),
             probe_kinds=np.array([r[2] for r in probe_results]),
             centroid_names=np.array(list(centroids.keys())),
             centroid_vals=np.array(list(centroids.values())),
             dim_std=dead_info["dim_std"],
             func_imp=dead_info["func_imp"],
             n_var_dead=dead_info["var_dead"],
             n_func_dead=dead_info["func_dead"],
             n_both_dead=dead_info["both_dead"],
             mono_mean=mono_mean)
    print(f"\n[done] all figures + results → {out_dir}/")


if __name__ == "__main__":
    main()
