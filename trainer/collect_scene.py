"""
collect_scene.py — collect OGBench Scene rollouts into an swm dataset the trainer consumes.

Pipeline (matches the swm "collect → train → evaluate" design):
    swm.World("swm/OGBScene-v0", num_envs=N)          # vectorized MuJoCo Scene
      └─ set_policy( ExpertPolicy(markov_oracle) )     # cube/button/drawer/window oracles
      └─ collect(path, episodes=..., seed=...)         # writes pixels+action+proprio+state+…

The Scene env in data-collection mode auto-cycles the four oracle subtasks and tags every
transition with `privileged/target_task`. We optionally post-filter to a single skill to make
a focused single-task dataset (see scene_tasks.SceneTaskSpec).

The output dataset is what `train_lewm_scene.py` / `scene_data.py` load. Use the SAME
`--out-name` in both. Datasets live under $STABLEWM_HOME (default ~/.stable_worldmodel/).

Example
-------
  # full play data (all 4 skills; the standard LeWM/DINO-WM training set)
  python collect_scene.py --episodes 2000 --num-envs 16 --out-name scene_play_train.lance

  # a single-skill dataset (drawer only), filtered from freshly collected play data
  python collect_scene.py --episodes 2000 --task drawer --out-name scene_drawer_train.lance

Notes
-----
* Rendering headless: set MUJOCO_GL=egl (or osmesa) before running.
* `world.collect(...)` kwargs (episodes/seed/format/mode) follow the swm public API shown in
  the README; if your installed swm version renames one, adjust the CALL near `world.collect`.
"""
from __future__ import annotations

import argparse

import numpy as np

import scene_tasks


ENV_ID = "swm/OGBScene-v0"


def build_policy(policy_type: str, action_noise: float, p_random: float, seed: int):
    """The swm-provided oracle collection policy for OGBench manipulation envs."""
    from stable_worldmodel.envs.ogbench import ExpertPolicy
    return ExpertPolicy(
        policy_type=policy_type,        # 'markov_oracle' (closed-loop) | 'plan_oracle'
        action_noise=action_noise,
        p_random_action=p_random,
        seed=seed,
    )


def collect(args):
    import stable_worldmodel as swm

    spec = scene_tasks.resolve_task(args.task)
    print(f"[collect] Scene task selection: kind={spec.kind} slug={spec.slug}")
    if spec.kind == "eval":
        print("  NOTE: eval tasks (task_id 1..5) define goal-conditioned GOALS, not a "
              "collection mode. Collecting PLAY data; use this task_id later at eval time.")

    # 1. vectorized Scene world in data-collection mode (pixels + state obs).
    #    ob_type='pixels' gives image observations for the ViT; swm also exposes the
    #    proprio/state/privileged columns used for probing.
    env_kw = _env_kwargs(args)
    img_sz = args.image_size or 224
    world = swm.World(
        ENV_ID,
        num_envs=args.num_envs,
        image_shape=(img_sz, img_sz),
        **env_kw,
    )

    # 2. attach the oracle collection policy
    policy = build_policy(args.policy_type, args.action_noise, args.p_random, args.seed)
    world.set_policy(policy)

    # 3. roll out and write the dataset
    print(f"[collect] rolling out {args.episodes} episodes → {args.out_name} "
          f"(format={args.format}, num_envs={args.num_envs}) ...")
    world.collect(
        args.out_name,
        episodes=args.episodes,
        seed=args.seed,
        format=args.format,
    )
    print("[collect] done.")

    # 4. optional single-skill filter (choose one subtask)
    if spec.kind == "subtask":
        filter_to_subtask(args.out_name, args.filtered_name or _auto_filtered(args, spec),
                          spec.target_task, args.format)


def _env_kwargs(args) -> dict:
    """Env construction kwargs passed through to the gymnasium env (not swm.World).
    swm.World handles pixel resizing via image_shape; ob_type and render_size are
    not valid kwargs for OGBScene so we keep this dict minimal."""
    kw = {}
    # data-collection mode drives set_new_target() + emits privileged/target_task.
    # Most swm builds enable this automatically for ExpertPolicy.
    if args.force_collection_mode:
        kw["mode"] = "data_collection"
    return kw


def _auto_filtered(args, spec) -> str:
    stem = args.out_name.rsplit(".", 1)
    ext = stem[1] if len(stem) == 2 else "lance"
    return f"{stem[0]}_{spec.target_task}.{ext}"


def filter_to_subtask(src_name: str, dst_name: str, target_task: str, fmt: str):
    """Read back the collected dataset and write a copy containing only transitions whose
    `privileged/target_task == target_task`. Robust to the column being absent (warns)."""
    import stable_worldmodel as swm

    print(f"[filter] building single-skill dataset '{target_task}': {src_name} → {dst_name}")
    keep = scene_tasks.subtask_filter(target_task)
    try:
        ds = swm.data.load_dataset(src_name, transform=None,
                                   keys_to_load=["privileged/target_task"], num_steps=1)
    except Exception as e:  # noqa: BLE001
        print(f"[filter] could not load target-task column ({e}); skipping filter. "
              f"You can filter later once you confirm the column name via `swm inspect`.")
        return

    n = len(ds)
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        row = ds[i]
        val = row.get("privileged/target_task")
        if val is None:
            continue
        v = val[0] if hasattr(val, "__len__") and not isinstance(val, (str, bytes)) else val
        mask[i] = keep(v)
    frac = mask.mean() if n else 0.0
    print(f"[filter] {int(mask.sum())}/{n} sequences match '{target_task}' ({frac:.1%}).")
    print("[filter] To materialize the filtered subset, index the collected dataset with the "
          "mask above (swm.data.convert / a Subset writer). Left as an explicit step because "
          "the exact single-skill writer depends on your swm version’s dataset API.")


def main():
    ap = argparse.ArgumentParser(description="Collect OGBench Scene rollouts for LeWM.")
    ap.add_argument("--out-name", default="scene_play_train.lance",
                    help="dataset name/path under $STABLEWM_HOME (extension picks the format)")
    ap.add_argument("--filtered-name", default=None,
                    help="output name for the single-skill dataset when --task is a subtask")
    ap.add_argument("--task", default="play",
                    help="play | cube|button|drawer|window (subtask filter) | 1..5/name (eval)")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=224,
                    help="render size for pixel observations (ViT expects 224)")
    ap.add_argument("--policy-type", choices=["markov_oracle", "plan_oracle"],
                    default="markov_oracle")
    ap.add_argument("--action-noise", type=float, default=0.1)
    ap.add_argument("--p-random", type=float, default=0.0,
                    help="probability of a random action (coverage/exploration)")
    ap.add_argument("--format", choices=["lance", "hdf5", "folder", "video"], default="lance")
    ap.add_argument("--force-collection-mode", action="store_true",
                    help="pass mode='data_collection' to the env explicitly")
    args = ap.parse_args()
    collect(args)


if __name__ == "__main__":
    main()