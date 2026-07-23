"""
evaluate_scene.py — model-predictive control evaluator for OGBench Scene.

Plans with a world model (LeWM / DINO-WM / TDWM) using swm's CEM or MPPI solvers and reports
goal-reaching success rate over the Scene evaluation tasks (task_id 1..5).

Pipeline (swm's collect → train → EVALUATE stage):
    swm.World("swm/OGBScene-v0", num_envs=N)
      model  = build_model(kind, action_input_dim, …)         # models_wm.py
      cost   = GoalConditionedCost(model)                      # Costable: ‖rollout(z0,a)_T − z_g‖²
      solver = CEMSolver / MPPISolver(model=cost, …)           # swm solvers
      policy = WorldModelPolicy(solver, PlanConfig(horizon, receding_horizon, action_block))
      world.set_policy(policy); world.evaluate(episodes, options={task_id, render_goal})

The cost is goal-conditioned, so eval runs in the env's TASK mode with render_goal=True (the
goal image is what the model plans toward). Task selection uses scene_tasks (task_id 1..5).

Examples
--------
  # TDWM with CEM on the default task (task2), 20 episodes
  MUJOCO_GL=egl python evaluate_scene.py --model tdwm --ckpt ckpts/tdwm_scene_epoch_100.pt \
      --solver cem --task 2 --episodes 20

  # LeWM with MPPI across all 5 tasks
  MUJOCO_GL=egl python evaluate_scene.py --model lewm --ckpt ckpts/lewm_scene_epoch_100.pt \
      --solver mppi --task all --episodes 20
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import scene_tasks
from models_wm import build_model
from wm_cost import GoalConditionedCost


ENV_ID = "swm/OGBScene-v0"


def build_transform(img_size=224):
    """ImageNet normalize + resize, applied to pixels/goal by WorldModelPolicy._prepare_info."""
    import stable_pretraining as spt
    from torchvision.transforms import v2 as T
    return T.Compose([
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Normalize(**spt.data.dataset_stats.ImageNet),
        T.Resize(size=img_size),
    ])


def build_solver(name, cost_model, args, device):
    from stable_worldmodel import solver as S
    common = dict(model=cost_model, num_samples=args.num_samples, n_steps=args.opt_steps,
                  device=device, seed=args.seed)
    name = name.lower()
    if name == "cem":
        return S.CEMSolver(topk=args.topk, var_scale=args.var_scale, **common)
    if name == "icem":
        return S.ICEMSolver(topk=args.topk, var_scale=args.var_scale, **common)
    if name == "mppi":
        return S.MPPISolver(topk=args.topk, var_scale=args.var_scale,
                            temperature=args.temperature, **common)
    if name in ("ps", "predictive_sampling"):
        return S.PredictiveSamplingSolver(noise_scale=args.var_scale, **common)
    raise ValueError(f"unknown solver '{name}' (cem|icem|mppi|ps)")


def infer_action_input_dim(args):
    """frameskip · raw action dim. Scene raw action = 5 (ee Δxyz, wrist, gripper)."""
    return args.frameskip * args.raw_action_dim


def make_policy(cost_model, args, device):
    from stable_worldmodel.policy import WorldModelPolicy, PlanConfig
    solver = build_solver(args.solver, cost_model, args, device)
    cfg = PlanConfig(horizon=args.horizon, receding_horizon=args.receding_horizon,
                     history_len=args.history_size, action_block=args.frameskip,
                     warm_start=True)
    tfm = build_transform(args.img_size)
    return WorldModelPolicy(solver=solver, config=cfg,
                            transform={"pixels": tfm, "goal": tfm})


def get_env_at(world, idx=0):
    """Unwrap the MegaWrapper stack to get the raw SceneEnv at position idx."""
    env = world.envs.envs[idx]
    while hasattr(env, 'env'):
        env = env.env
    return env


def run_episode(world, cost_model, opts, device, tfm, seed, max_steps=500):
    """Reset the world, cache the rendered goal, then run one episode.

    Returns True if the agent succeeded, False otherwise.
    """
    from PIL import Image as PILImage
    _, world.infos = world.envs.reset(seed=seed, options=opts)
    # Signal episode start so the policy clears its action history buffer.
    world.infos['_needs_flush'] = np.ones((world.num_envs, 1), dtype=bool)

    # OGBScene's swm wrapper doesn't expose goal pixels in the info dict.
    # Instead we read _cur_goal_rendered directly from the innermost env after
    # reset (set by ManipSpaceEnv.initialize_task_env when render_goal=True).
    raw_env = get_env_at(world, idx=0)
    goal_img = getattr(raw_env, '_cur_goal_rendered', None)
    if goal_img is None:
        raise RuntimeError(
            "_cur_goal_rendered is None — ensure options contain render_goal=True "
            "and the env was created without ob_type override")
    goal_tensor = tfm(PILImage.fromarray(goal_img)).unsqueeze(0).to(device)
    cost_model.set_goal(goal_tensor)

    success = False
    for _ in range(max_steps):
        with torch.no_grad():
            actions = world.policy.get_action(world.infos)
        _, world.rewards, world.terminateds, world.truncateds, world.infos = \
            world.envs.step(actions)
        success = bool(
            np.any(np.array(world.infos.get('success', [[False]])).astype(bool))
        )
        done = bool(np.any(np.array(world.terminateds))) or \
               bool(np.any(np.array(world.truncateds)))
        if success or done:
            break

    return success


def evaluate_task(world, cost_model, args, task_id, device, tfm):
    opts = scene_tasks.eval_reset_options(task_id, render_goal=True)
    print(f"\n[eval] task_id={task_id} ({scene_tasks.SCENE_EVAL_TASKS[task_id]}) "
          f"episodes={args.episodes} solver={args.solver} horizon={args.horizon}")

    successes = []
    for ep in range(args.episodes):
        s = run_episode(world, cost_model, opts, device, tfm,
                        seed=args.seed + ep, max_steps=args.max_steps)
        successes.append(float(s))
        print(f"  ep {ep + 1}/{args.episodes}: success={s}")

    sr = float(np.mean(successes)) if successes else float('nan')
    print(f"[eval] task_id={task_id}: success_rate={sr:.3f}")
    return sr


def main():
    ap = argparse.ArgumentParser(description="CEM/MPPI evaluator for LeWM/DINO-WM/TDWM on Scene")
    ap.add_argument("--model", choices=["lewm", "dinowm", "tdwm"], required=True)
    ap.add_argument("--ckpt", default=None, help="model checkpoint (state_dict)")
    ap.add_argument("--task", default="2", help="'all' | 1..5 | name (which eval task_ids)")
    ap.add_argument("--solver", default="cem", choices=["cem", "icem", "mppi", "ps"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=8)
    # planning
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--receding-horizon", type=int, default=1)
    ap.add_argument("--num-samples", type=int, default=300)
    ap.add_argument("--opt-steps", type=int, default=30, help="solver iterations")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--var-scale", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.5, help="MPPI temperature")
    ap.add_argument("--dense-cost", action="store_true", help="add per-step goal distance")
    ap.add_argument("--cost-metric", choices=["l2", "cosine"], default="l2")
    # model / obs
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--raw-action-dim", type=int, default=5)
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--embed-dim", type=int, default=192)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patch-size", type=int, default=14)
    ap.add_argument("--encoder-scale", default="tiny")
    ap.add_argument("--dino-name", default="facebook/dinov2-small")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=500, help="max env steps per episode")
    args = ap.parse_args()

    device = (torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if torch.backends.mps.is_available() else
              torch.device("cpu"))
    print(f"[eval] device={device}  model={args.model}  solver={args.solver}")

    action_input_dim = infer_action_input_dim(args)
    model = build_model(
        args.model, action_input_dim, embed_dim=args.embed_dim, img_size=args.img_size,
        patch_size=args.patch_size, encoder_scale=args.encoder_scale,
        lewm_ckpt=args.ckpt if args.model == "lewm" else None,
        dino_name=args.dino_name, history_size=args.history_size)
    if args.ckpt and args.model != "lewm":
        sd = torch.load(args.ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval] loaded {args.ckpt} (missing={len(missing)} unexpected={len(unexpected)})")
    model = model.to(device).eval()

    cost_model = GoalConditionedCost(model, dense=args.dense_cost, metric=args.cost_metric)

    import stable_worldmodel as swm
    world = swm.World(ENV_ID, num_envs=args.num_envs, image_shape=(args.img_size, args.img_size))
    world.set_policy(make_policy(cost_model, args, device))

    tfm = build_transform(args.img_size)

    spec = scene_tasks.resolve_task(args.task if args.task != "all" else None)
    task_ids = list(scene_tasks.SCENE_EVAL_TASKS) if args.task == "all" else \
        [spec.task_id or scene_tasks.DEFAULT_TASK_ID]

    results = {tid: evaluate_task(world, cost_model, args, tid, device, tfm)
               for tid in task_ids}
    print("\n" + "=" * 60)
    print(f"MPC evaluation — model={args.model} solver={args.solver}")
    for tid, sr in results.items():
        print(f"  task{tid} ({scene_tasks.SCENE_EVAL_TASKS[tid]:16}): success_rate = {sr}")
    vals = [v for v in results.values() if isinstance(v, (int, float)) and not np.isnan(v)]
    if vals:
        print(f"  mean success_rate = {np.mean(vals):.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()