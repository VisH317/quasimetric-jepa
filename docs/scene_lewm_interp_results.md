# LeWM Scene — Interpretability & Planning Efficacy Results

**Model**: LeWM (ViT-tiny D=192) + SIGReg, trained on `scene_train_500.lance`  
**Best checkpoint**: `checkpoints/lewm_full/lewm_scene_final_best.pt` (val=**0.0361** @ epoch 126/138, training complete)  
**Training status**: COMPLETE — early stopped at epoch 141 (patience=15, last best epoch 126).  
**Scripts**: `interp/scene_probes.py`, `interp/scene_probes_ext.py`, `interp/scene_probes_ext2.py`  
**Figures**: `probe_outputs/scene_lewm/fig_01` through `fig_15`

---

## 1. Training Summary

| Phase | Metric | Value |
|---|---|---|
| HPO best trial (trial 14, 10 epochs) | val_loss | 0.1252 |
| Full training best | val_loss | **0.0471** (epoch 55, still improving) |
| Final train loss at best | train_loss | ~0.044 |
| Overfitting gap | val − train | ~+0.003 (negligible) |
| Training trajectory | val milestones | 0.0987@ep11 → 0.0795@ep16 → 0.0730@ep18 → 0.0487@ep40 → 0.0471@ep55 |

**HPO optimal hyperparameters** (Optuna TPE, 15 trials):

| Parameter | Value |
|---|---|
| lr | 1.822e-05 |
| weight_decay | 7.99e-03 |
| sigreg_weight | 0.01084 |
| warmup_frac | 0.01435 |
| grad_clip | 0.794 |

The winning regime: low lr (1.8e-5) + light SIGReg (0.01). High-SIGReg trials (0.2–0.3) all diverged to val>0.7; the regularizer acts as a floor, not a driver.

---

## 2. Linear Probe Map (`fig_01_probe_summary.png`)

All probes: ridge regression (R²) for continuous features, logistic regression (AUC) for binary. Latents standardized before fitting. 3000 frames, 75/25 train/test split.

### Binary state probes (AUC)

| Feature | AUC | Interpretation |
|---|---|---|
| `button_0_state` | **1.000** | Perfectly linearly separable — button pressed/not is a primary latent axis |
| `button_1_state` | **0.998** | Same |
| `window_open` (pos > 0.05) | **0.970** | Window state cleanly encoded |
| `gripper_contact` | **0.794** | Moderate — contact is noisy/brief |

### Continuous position probes (R²)

| Feature | R² | Interpretation |
|---|---|---|
| `drawer_pos` (1D open amount) | **0.964** | Near-perfect encoding of drawer state |
| `window_pos` (1D) | **0.838** | Window position well encoded |
| `effector_pos` (3D) | **0.789** | Arm end-effector position strong |
| `block_dist_to_goal` | **0.543** | Task-progress signal present |
| `drawer_dist_to_goal` | **0.443** | Goal-relative distance accessible |
| `block_pos` (3D) | **0.404** | Cube position notably weaker — ~50% gap vs drawer |
| `effector_yaw` | 0.142 | Weak orientation |

### Velocity probes (R²)

| Feature | R² | Interpretation |
|---|---|---|
| `joint_vel_6D` | 0.171 | Very low — consistent with PushT finding |
| `gripper_vel` | 0.124 | Low |
| `drawer_vel` | **-0.017** | Zero — model doesn't encode drawer velocity at all |
| `window_vel` | **-0.003** | Zero |
| `block_yaw` | -0.124 | No orientation encoding for cube |

**Key insight**: The model encodes *what state objects are in* (drawer open R²=0.964, buttons AUC=1.0) but not *how fast they are changing* (all velocities near zero). This is consistent with the PushT finding and reflects the JEPA training objective: predicting the next frame representation only requires knowing where objects are, not their velocity.

---

## 3. Dead Dimension Analysis (`fig_08_dead_dims.png`)

SIGReg (sigreg_weight=0.01) successfully prevented dimension collapse despite the low weight.

| Metric | Count | % of 192 |
|---|---|---|
| Variance-dead dims (std < 0.1) | **0** | **0%** |
| Function-dead dims (<5% probe importance) | **0** | **0%** |
| Both dead | **0** | **0%** |

All 192 dimensions are both variance-active and functionally active. The variance spectrum is not flat — there is structure in which dims carry more variance — but no dims have collapsed to zero. SIGReg at 0.01 was sufficient.

---

## 4. Probe–PCA Alignment (`fig_09_probe_pca_align.png`)

For each probe, ridge weights are projected into the PCA basis to find which PCA components carry the probe's information. The **centroid** = energy-weighted average PC rank (rank 0 = highest variance, rank 191 = lowest).

**This is the opposite of the PushT finding.** In PushT, task features (block position, velocity) lived in *low-variance* PCA directions (centroid >130/191). In Scene, the most task-relevant binary features live in *high-variance* directions:

| Feature | Centroid PC | Interpretation |
|---|---|---|
| `button_1_state` | **11.7** | Lives in top-12 PCA components (high variance) |
| `button_0_state` | **19.5** | Lives in top-20 PCA components (high variance) |
| `drawer_vel` | 26.2 | Moderate variance direction (but R²=−0.02 — direction exists, content doesn't) |
| `window_open` | 36.2 | Upper-third variance |
| `gripper_contact` | 41.5 | Upper-third variance |
| `window_vel` | 50.1 | Upper-quarter variance |
| `block_pos_3D` | 102.2 | Middle variance band |
| `joint_vel_6D` | 105.5 | Middle variance band |
| `effector_pos_3D` | 111.5 | Middle variance band |
| `drawer_pos` | 114.1 | Middle variance band |
| `drawer_dist_to_goal` | 113.0 | Middle variance band |
| `window_pos` | 126.5 | Lower-third variance |
| `block_yaw` | 127.8 | Lower-third (not encoded anyway) |
| `block_dist_to_goal` | **145.8** | Low-variance directions |

**Interpretation**: The Scene model has better alignment between PCA variance and task relevance than PushT. Button states (the most task-critical binary signals for tasks 1–2) are in the *highest-variance* PCA directions — the PCA naturally captures them. This suggests the training on multi-task play data caused the dominant variance directions to track the most frequently-changed state variables (buttons get pressed in nearly every episode).

However, `block_dist_to_goal` (R²=0.543) lives at centroid PC=145 — deep in low-variance territory. For block manipulation tasks (tasks 3–5), the latent geometry is less favorable for CEM planning.

---

## 5. Subtask Clustering (`fig_07_subtask_pca.png`)

Active skill inferred from effector proximity (nearest object). No `privileged/target_task` column in this dataset.

| Skill | Frames | Intra-cluster std |
|---|---|---|
| drawer | 1325 (44%) | 7.91 |
| window | 1205 (40%) | 6.81 |
| cube   | 470  (16%) | 7.59 |
| button | 0    (0%)  | — |

Button skill never inferred via proximity — either buttons are at a fixed location close to the rest position, or the oracle never drives the arm near a button without also being near another object. The drawer/window/cube skills are well-represented but overlap substantially in 2D PCA, suggesting the model does not separate skills cleanly in the top-2 PCs.

---

## 6. Per-State-Regime Probes (`fig_10_perstate_probes.png`)

Split by drawer state: closed (≤0.05), partial (0.05–0.15), open (>0.15).

| Regime | Samples |
|---|---|
| drawer closed (≤0.05) | ~3000 (all) |
| drawer partial | 0 |
| drawer open | 0 |

In 3000 randomly sampled frames, the drawer is almost never open. This reflects the play dataset composition: drawer-open demonstrations are rare relative to the total. The per-regime comparison is degenerate for this split. **Implication**: the R²=0.964 for drawer_pos is computed overwhelmingly on closed-drawer frames — the model knows the drawer is at its rest position. Whether it can track the drawer *during* opening is not confirmed by this probe.

---

## 7. Goal-Reaching Monotonicity (`fig_06_goal_distance.png`)

For each oracle episode (40 episodes × 60 steps), z_goal = latent of last frame.  
Metric: fraction of steps where ||z_t − z_goal|| decreases.

| Metric | Value |
|---|---|
| Mean monotonicity | **0.540** |
| Median monotonicity | **0.534** |
| Episodes with >50% monotone | **78%** |
| Random baseline | 0.500 |

The model is only marginally better than random (0.54 vs 0.50). This is the most direct planning-efficacy metric and represents a significant limitation: CEM/MPPI minimizing `||z_T − z_goal||²` will see a cost landscape that is noisy and non-monotone along the natural path. The solver needs to be run with high sample count and many iterations to find good plans despite this.

**Why it's low**: Goal-reaching monotonicity requires that the latent trajectory naturally converges toward the goal representation. But since the model doesn't encode velocity, it cannot distinguish "moving toward goal" from "moving at rest near goal" — both look similar in latent space until the object actually arrives.

---

## 8. Trajectory Straightening (`fig_04_straightening.png`, `fig_05_rollout_overlay.png`)

Chord/arc ratio: 1.0 = perfectly straight trajectory, <1.0 = curved.

| | Mean | Median |
|---|---|---|
| GT trajectories | **0.135** | 0.093 |
| Model rollouts | **0.681** | 0.759 |

**Model rollouts are 5× straighter than GT.** The imagined trajectory collapses toward a near-linear path in latent space. Two effects:

1. **Helpful for planning**: The cost landscape from a model rollout is smooth, making CEM/MPPI optimization tractable with fewer samples.
2. **Harmful for fidelity**: The model underestimates the curvature of real trajectories — it will underestimate how much the arm needs to "detour" around obstacles or through contact.

---

## 9. Latent Interpolation Fidelity (`fig_11_interpolation.png`)

Linear z-interpolation between episode start and end latents, decoded via the drawer_pos probe ridge weights.

The decoded drawer_pos under linear interpolation is approximately monotone for most episodes — suggesting the drawer state dimension is locally linear in the latent space. This is consistent with R²=0.964 and a low centroid PC (the probe information is well-structured).

**Planning implication**: For tasks involving drawer manipulation, straight-line planning in latent space (as CEM effectively does) is geometrically reasonable. The latent linearly encodes the interpolation between "drawer closed" and "drawer open" states.

---

## 10. Planning Efficacy Summary

| Property | Assessment | Score |
|---|---|---|
| Object state encoding (drawer, buttons) | Excellent | ✅ |
| Effector position encoding | Good | ✅ |
| Goal-distance signal | Present (R²=0.54) | ⚠️ |
| Goal-reaching monotonicity | Near-random (0.54) | ❌ |
| Velocity encoding | Zero | ❌ |
| Latent space linearity (drawer) | Good | ✅ |
| Block position encoding | Moderate (0.40) | ⚠️ |
| Skill separation in PCA | Weak (overlapping) | ⚠️ |
| Dead dimensions | None (SIGReg effective) | ✅ |
| PCA–task alignment (buttons) | High-variance aligned | ✅ |
| PCA–task alignment (block goal) | Low-variance misaligned | ❌ |

**Expected task performance ordering** (tasks 1–5):
- **Task 1 (open)** and **Task 2 (unlock_and_lock)**: drawer/window/button — should work best. Buttons AUC=1.0, drawer_pos R²=0.964.
- **Task 3 (rearrange_medium)** and **Task 5 (rearrange_hard)**: block manipulation — limited by block_pos R²=0.404, zero orientation encoding.
- **Task 4 (put_in_drawer)**: compound (block + drawer) — partial benefit from drawer encoding, hurt by weak block position.

---

---

## 11. Study 1 — Temporal Delta Probes (`fig_12_delta_probes.png`)

**Question**: Is velocity implicitly encoded in the *temporal delta* z_t − z_{t-1}, even though single-frame probes show near-zero velocity R²?

| Feature | single-frame R² | delta (z_t−z_{t-1}) R² | history [z_{t-1};z_t] R² | Best |
|---|---|---|---|---|
| drawer_vel (stored) | 0.031 | 0.502 | 0.542 | history |
| window_vel (stored) | 0.004 | 0.124 | 0.116 | delta |
| drawer_vel (derived Δpos) | 0.031 | 0.530 | 0.570 | history |
| window_vel (derived Δpos) | 0.031 | 0.138 | 0.146 | history |
| block_speed (derived Δpos) | 0.461 | 0.005 | 0.481 | history |
| effector_speed (derived Δpos) | 0.551 | 0.120 | 0.598 | history |
| joint_vel (stored) | 0.167 | 0.095 | 0.219 | history |

**Key findings**:

1. **Drawer and window velocity (0.03 → 0.54)**: A massive jump — the model implicitly encodes articulated-object velocity in the temporal delta. Probing a single frame for drawer_vel gives R²≈0.03 (near zero), but probing z_t − z_{t-1} gives R²=0.53. This means the model's encoder learns *change detection* for articulated objects: the delta of two consecutive encodings is strongly predictive of their velocities, even though neither encoding alone is.

2. **Block speed and effector speed (~0.5 from single frame)**: These are already accessible from single frames, likely due to a position-speed correlation in the dataset (e.g. blocks in transit occupy intermediate positions that correlate with higher measured speed). The delta barely adds information.

3. **History concat always best**: Appending both frames [z_{t-1}; z_t] is consistently the best representation. The model can use both position context (from z_{t-1}) and change signal (from z_t − z_{t-1}).

4. **Planning implication**: If CEM plans with an action history window (the model's `history_size=3`), the planning cost function sees this temporal delta implicitly — which may explain why the model can make progress even when single-frame goal monotonicity was only 0.54.

---

## 12. Study 2 — Goal Discriminability (`fig_13_goal_discriminability.png`)

**Question**: On episodes where a state actually changes, does latent distance ||z_t − z_goal|| correlate with ground-truth state distance?

| Feature | Active episodes (out of 100) | Spearman r (mean) |
|---|---|---|
| drawer_pos | 0/100 | — |
| window_pos | 2/100 | — (too few) |
| button_0 | 1/100 | — (too few) |
| block_dist to goal | 13/100 | **0.488** |

**Key findings**:

1. **Dataset composition dominates**: The play dataset is heavily composed of near-static scenes. In 100 random 60-step trajectories, essentially no episodes show meaningful drawer/window changes (Δpos < 0.05). This is the same bottleneck as the per-regime probe analysis.

2. **Block_dist Spearman=0.488**: Among the 13 block-moving episodes, the correlation between latent goal distance and ground-truth state distance is near-random (0.488 vs 0.5 baseline). The model's representation of "progress toward block goal position" is not captured by ||z_t − z_goal||.

3. **Interpretation**: Goal discriminability failures compound with goal monotonicity (0.54). The latent space is not organized so that proximity to goal means progress toward it. This is the core challenge for CEM planning: the optimization objective ||z_T − z_goal||² is a weak proxy for true task completion.

---

## 13. Study 3 — Probe Weight Orthogonality (`fig_14_probe_orthogonality.png`)

**Question**: Do different scene features share latent dimensions, causing interference in a linear planning cost?

High cosine similarity (|cos| > 0.3) between probe weight vectors:

| Feature pair | Cosine similarity | Interpretation |
|---|---|---|
| effector_pos ↔ joint_vel | **+0.835** | Very high — kinematically coupled (joint angles → effector pos) |
| block_pos ↔ effector_pos | **+0.769** | High — arm-near-block proximity may live in shared dims |
| block_pos ↔ joint_vel | **+0.725** | High — kinematic chain contamination in block representation |
| button_0 ↔ button_1 | **−0.306** | Mild negative — possibly encoded on same axis in opposite directions |

**Key findings**:

1. **Kinematic entanglement (effector, joint_vel, block_pos)**: These three features form a highly entangled cluster (cos 0.72–0.84). This makes sense physically — joint angles determine effector position — but their entanglement in the latent space means the model does not cleanly separate "where is the block" from "where is the arm." For block manipulation tasks, this could cause the planner to find adversarial actions that satisfy the block-position probe geometry while actually moving the arm.

2. **Button anti-correlation**: Button 0 and button 1 states are mildly negatively correlated in latent space (cos=−0.31). This could reflect that pressing one button often correlates with NOT pressing the other, or that they're encoded on opposite ends of a single binary axis.

3. **Clean separations**: drawer_pos, window_pos, and gripper_vel are nearly orthogonal to everything else (|cos| < 0.2). The model has cleanly dedicated separate latent directions to these features.

4. **Planning implication**: CEM optimizing a cost that mixes effector_pos and block_pos components will see interference from the entangled dims. Disentangled objective design (e.g. separate cost heads per object) would be more robust.

---

## 14. Study 4 — Action Sensitivity (`fig_15_action_sensitivity.png`)

**Question**: Which action dimensions have the largest effect on the model's predicted next latent state?

Numerical Jacobian via finite differences (ε=0.1, 200 states × 5 action dims × 2 perturbations):

| Action dim | Mean ||Δz||/||Δa|| | Std | Relative rank |
|---|---|---|---|
| ee_z (vertical) | **0.1939** | 0.0669 | 1st |
| ee_y (depth/in-out) | 0.1453 | 0.0584 | 2nd |
| gripper (open/close) | 0.1222 | 0.0323 | 3rd |
| wrist rotation | 0.0618 | 0.0267 | 4th |
| ee_x (lateral) | 0.0524 | 0.0184 | 5th (weakest) |

**max/min sensitivity ratio: 3.70×** — good differentiation; the model clearly distinguishes action effects.

**Key findings**:

1. **Vertical (z) most sensitive**: Moving the arm up/down creates the largest change in predicted latent state. This makes task-structural sense: lifting the arm above the table height vs. inserting it into the drawer changes what's visible and what can be manipulated most dramatically.

2. **Lateral (x) least sensitive**: Small lateral movements have minimal latent effect. This could reflect that the environment's task-relevant objects are primarily distributed in the depth (y) and vertical (z) axes.

3. **Gripper 3rd most sensitive**: Despite being a binary-style action, open/close causes substantial latent change — consistent with gripper_contact AUC=0.794 showing the model encodes contact state.

4. **Wrist low sensitivity**: Rotation around the wrist is nearly as insensitive as lateral translation. Consistent with effector_yaw R²=0.142 — the model essentially ignores wrist orientation.

5. **Good differentiation (3.7×)**: The model's dynamics are action-sensitive and differentiated. A naive model with uniform sensitivity would produce ratio ≈1×. The 3.7× ratio means CEM gradient signals are informative about action direction, which is necessary (though not sufficient) for effective planning.

6. **Per-state variance (violin)**: The violin distribution shows significant per-state variation (σ/μ ≈ 0.33), meaning action sensitivity is state-dependent. Sensitivity is higher near critical contact configurations and lower in free space.

---

## 15. Next Steps

1. **Run eval** on all 5 tasks with the best checkpoint to validate the predicted ordering.
2. **DINO-WM comparison**: run the same probe suite on a DINO-WM baseline. Target: vel_fwd single >0.6 (LeWM=0.41), velocity centroid <80 (LeWM=111), goal monotonicity >0.65 (LeWM=0.54).
3. **Longer training**: best checkpoint epoch advances as training continues (last seen val=0.0471 @ epoch 55).
4. **Investigate drawer-open regime**: collect or filter for frames where drawer_pos > 0.1 and rerun probes to test whether R²=0.964 holds during active manipulation.
5. **Action sensitivity with history**: Repeat study 4 with a running action history (as used during planning) to see if history context modulates sensitivity.
