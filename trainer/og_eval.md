# MPC evaluator for Scene — CEM/MPPI with LeWM / DINO-WM / TDWM

Plans with a world model using swm's samplers and reports goal-reaching success on the Scene
eval tasks. Companion to the collect/train scripts.

## Files

| File | Role |
|---|---|
| `models_wm.py` | `LeWMWrapper`, `DINOWM`, `TDWM` behind one adapter (`encode_obs`, `rollout_latent`, `training_step`). |
| `wm_cost.py` | `GoalConditionedCost` — the `Costable` wrapper (`get_cost`) all swm solvers need. |
| `evaluate_scene.py` | Loads a model → cost → CEM/MPPI solver → `WorldModelPolicy` → `world.evaluate`. |
| `train_wm_scene.py` | Trains DINO-WM / TDWM on the Scene dataset (LeWM uses `train_lewm_scene.py`). |

## How it plugs into swm

Every swm solver (`CEMSolver`, `MPPISolver`, `ICEMSolver`, `PredictiveSamplingSolver`, …)
takes a model implementing **`Costable`**: `get_cost(info_dict, action_candidates) -> (B, S)`,
lower = better. `GoalConditionedCost` implements it uniformly for all three models:

```
z0 = model.encode_obs(current_frame);  zg = model.encode_obs(goal_frame)
zT = model.rollout_latent(z0, candidate_actions)[:, -1]
cost = ‖zT − zg‖²          # + mean per-step distance if --dense-cost
```

So the same evaluator drives any model that can encode a frame and roll a latent forward.

## The three models

- **LeWM** — the model you trained (`train_lewm_scene.py`); ViT-tiny + JEPA predictor + SIGReg.
- **DINO-WM** (Zhou et al. 2025) — **frozen DINOv2** patch features + an action-conditioned
  transformer latent predictor, one-step L2 teacher forcing. Implemented in `models_wm.DINOWM`.
- **TDWM** — **TD-JEPA-style** (Temporal-Difference JEPA, [arXiv 2510.00739](https://arxiv.org/abs/2510.00739)):
  trainable encoder + one-step latent dynamics (for planning) trained with a **temporal-
  difference** latent objective — a bootstrapped discounted-successor target via an EMA target
  network, on top of one-step consistency, plus a variance floor. Implemented in `models_wm.TDWM`.

### Note on "TDWM" (please confirm)
There is no public TDWM repo, so I implemented the temporal-difference JEPA idea as
*inspiration* (matches your "use as inspiration/validation, no repo access" framing). Two nearby
things exist if you meant one of them instead — both slot behind the same `Costable` adapter:
- **TD-MPC2** — the temporal-difference baseline shipped *inside* swm (actor + Q-ensemble; cost
  is negative discounted return, not goal distance). Say the word and I'll wrap swm's TD-MPC2.
- **swm DINO-WM** (`stable_worldmodel.wm.prejepa`) — the exact patch-level reference DINO-WM;
  my `DINOWM` is a faithful standalone reimplementation you can swap for it.

## Run

```
# train the non-LeWM models first (LeWM via train_lewm_scene.py)
MUJOCO_GL=egl python train_wm_scene.py --model tdwm   --dataset scene_play_train.lance --epochs 100
MUJOCO_GL=egl python train_wm_scene.py --model dinowm --dataset scene_play_train.lance --epochs 100

# evaluate with CEM (default task) or MPPI (all 5 tasks)
MUJOCO_GL=egl python evaluate_scene.py --model tdwm --ckpt checkpoints/tdwm_scene_epoch_100.pt \
    --solver cem  --task 2   --episodes 20 --num-samples 300 --horizon 5
MUJOCO_GL=egl python evaluate_scene.py --model lewm --ckpt checkpoints/lewm_scene/lewm_scene_epoch_100.pt \
    --solver mppi --task all --episodes 20
```

Key knobs: `--solver {cem,icem,mppi,ps}`, `--horizon`, `--receding-horizon`, `--num-samples`,
`--opt-steps`, `--topk`, `--temperature` (MPPI), `--dense-cost`, `--cost-metric {l2,cosine}`.
`--task` accepts `all` or a scene_tasks spec (`1..5` / name). Eval runs the env in task mode with
`render_goal=True` so the goal image is available to the cost.

## Version-sensitive spots (flagged in-code)

- `world.evaluate(..., options={task_id, render_goal})` — the task-passing kwarg follows the swm
  public API; `evaluate_scene.evaluate_task` falls back if your version differs.
- `WorldModelPolicy(transform={...})` keys (`pixels`/`goal`) and the goal key inside `info_dict`
  (`goal_pixels`/`goal`) are read defensively in `wm_cost`; adjust the key lists if `swm inspect`
  shows different names for Scene.
- `action_block = frameskip`: `GoalConditionedCost` tiles a raw-dim action to the model's
  `frameskip·raw` input if the solver hands per-step raw actions.
```