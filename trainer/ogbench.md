# LeWM + SIGReg on OGBench Scene — collect → train

Four scripts that plug into `stable-worldmodel` (swm) to collect Scene rollouts and train the
LeWM architecture (ViT-tiny encoder + JEPA predictor + action embedder) with the SIGReg
anti-collapse loss, mirroring the reference `scripts/train/lewm.py` but wired to Scene and
runnable as a single process.

## Files

| File | Role |
|---|---|
| `scene_tasks.py` | Task-selection method for Scene (shared vocabulary). |
| `collect_scene.py` | Roll out the oracle policy and write an swm dataset. |
| `scene_data.py` | Load that dataset + transforms into train/val DataLoaders. |
| `train_lewm_scene.py` | Train LeWM + SIGReg on the loaded dataset. |
| `scene.yaml` | Drop-in Hydra data config for the *exact* reference trainer. |

## Environment

```
pip install stable-worldmodel ogbench       # swm pulls in stable_pretraining, jepa, etc.
export STABLEWM_HOME=~/.stable_worldmodel    # where datasets + checkpoints live
export MUJOCO_GL=egl                         # headless rendering for collection
```

## The Scene task-selection method

Scene = 1 cube, 2 buttons, a drawer, a window (UR5e arm). Two senses of "task":

- **Collection subtasks** (oracle skills): `cube`, `button`, `drawer`, `window`. In
  data-collection ("play") mode the env interleaves all four and tags each transition with
  `privileged/target_task`. Picking one *filters* play data into a single-skill dataset.
- **Evaluation tasks** (`task_id` 1–5): the five named init/goal configs
  (`open`, `unlock_and_lock` [default], `rearrange_medium`, `put_in_drawer`, `rearrange_hard`).
  Use these for goal-conditioned rollouts / MPC eval and to name which dynamics regime a
  downstream Koopman/probe analysis targets.

```python
from scene_tasks import resolve_task, eval_reset_options, describe
print(describe())
resolve_task("drawer")   # -> subtask filter
resolve_task(2)          # -> eval goal task_id=2 (reset_options for env.reset)
eval_reset_options(4, render_goal=True)   # {'task_id': 4, 'render_goal': True}
```

## 1) Collect

```
# standard play data (all four skills — the usual LeWM/DINO-WM training set)
MUJOCO_GL=egl python collect_scene.py \
    --episodes 2000 --num-envs 16 --out-name scene_play_train.lance

# single-skill (drawer) — collects play data, then reports the drawer-only mask
MUJOCO_GL=egl python collect_scene.py \
    --episodes 2000 --task drawer --out-name scene_play_train.lance
```

Datasets are written under `$STABLEWM_HOME`. Inspect columns with `swm inspect scene_play_train`.
Prefer not to collect? Point `--dataset` at an official OGBench set instead
(`scene_tasks.ogbench_dataset_name(visual=True)` → `visual-scene-play-v0`, loadable via
`ogbench.make_env_and_datasets`).

## 2) Train

```
MUJOCO_GL=egl python train_lewm_scene.py \
    --dataset scene_play_train.lance \
    --epochs 100 --batch-size 128 --sigreg-weight 0.09 \
    --run-name lewm_scene --out-dir checkpoints/lewm_scene
```

Objective (identical to the reference):
`loss = ‖predict(ctx) − next_emb‖² + 0.09 · SIGReg(emb)`, ViT-tiny (D=192), history 3,
1-step prediction, frameskip 5. Scene's 5-D action → encoder input `5·5 = 25` (inferred from
the dataset, no manual change vs. PushT). Checkpoints save a portable `state_dict` each epoch
(loads into your PushT-style loader with the ViT key remap) plus a best-effort swm-native file.

### Exact-reproduction alternative (Hydra)

Copy `scene.yaml` to `scripts/train/config/data/scene.yaml` and run the reference loop:

```
python scripts/train/lewm.py data=scene output_model_name=lewm_scene
```

## Orchestration contract

`collect_scene.py --out-name X` → `train_lewm_scene.py --dataset X`. The dataset name is the
only coupling. `scene_data.py` reproduces the reference's transform pipeline (ImageNet image
preprocessing + per-column normalizers) and drops any optional key (`proprio`/`state`/
`privileged/*`) the collected dataset happens to lack, so training won't crash on a missing
column — but those columns are worth keeping for the downstream probing/Koopman work.

## Version-sensitive spots (flagged in-code)

- `world.collect(...)` kwargs and the Scene data-collection-mode toggle follow the swm public
  API (README). If your installed swm renames one, adjust the single `world.collect` call in
  `collect_scene.py` (and `_env_kwargs`).
- The single-skill *writer* (materializing the filtered subset) is left explicit because the
  exact dataset-subset API differs across swm versions; `collect_scene.filter_to_subtask`
  computes and reports the mask.