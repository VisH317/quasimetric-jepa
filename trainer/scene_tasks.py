"""
scene_tasks.py — task-selection method for OGBench Scene (swm/OGBScene-v0).

Scene contains ONE cube, TWO buttons, a DRAWER, and a WINDOW manipulated by a UR5e arm.
There are two distinct notions of "task", and this module exposes both so the collection
script and the training/eval scripts can share one vocabulary.

1. COLLECTION SUBTASKS (the oracle skills).
   In data-collection ("play") mode the env repeatedly calls `set_new_target`, which samples
   a `target_task ∈ {cube, button, drawer, window}` and drives the matching oracle. Every
   stored transition is tagged with `privileged/target_task`. Choosing a subtask here means
   *filtering* the collected play data down to one skill (a single-skill dataset), since the
   env itself interleaves all four during collection.

2. EVALUATION TASKS (the 5 named goals, task_id 1..5).
   Scene defines five init/goal configurations (from SceneEnv.set_tasks). `task_id=2`
   (`unlock_and_lock`) is the OGBench default. These are what you pass to `env.reset(options=
   {task_id, render_goal})` for goal-conditioned rollouts / MPC eval, and they name which
   dynamics regime a downstream probe or Koopman fit is being run against.

Nothing here imports swm or mujoco, so it is safe to import from any script.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ── collection subtasks (oracle skills) ─────────────────────────────────────────
SCENE_SUBTASKS = ("cube", "button", "drawer", "window")

# ── the 5 evaluation tasks (task_id -> name), from SceneEnv.set_tasks() ──────────
SCENE_EVAL_TASKS = {
    1: "open",              # task1_open           — open drawer + window
    2: "unlock_and_lock",   # task2_unlock_and_lock — DEFAULT (buttons toggle locks)
    3: "rearrange_medium",  # task3_rearrange_medium
    4: "put_in_drawer",     # task4_put_in_drawer   — place cube inside drawer
    5: "rearrange_hard",    # task5_rearrange_hard
}
DEFAULT_TASK_ID = 2         # SceneEnv sets _reward_task_id = 2 when unspecified


@dataclass(frozen=True)
class SceneTaskSpec:
    """Resolved task selection, consumed by both collection and training/eval.

    kind='eval'    -> a named goal task (task_id in 1..5); use `reset_options` at env reset.
    kind='subtask' -> a single oracle skill; use `target_task` to filter collected play data.
    kind='play'    -> all four skills interleaved (the standard LeWM/DINO-WM training set).
    """
    kind: str                                  # 'play' | 'subtask' | 'eval'
    task_id: int | None = None                 # eval task in 1..5
    task_name: str | None = None               # human-readable name
    target_task: str | None = None             # subtask skill in SCENE_SUBTASKS
    render_goal: bool = False
    reset_options: dict = field(default_factory=dict)

    @property
    def slug(self) -> str:
        """Short filename-safe id, e.g. 'play', 'subtask-drawer', 'task2-unlock_and_lock'."""
        if self.kind == "play":
            return "play"
        if self.kind == "subtask":
            return f"subtask-{self.target_task}"
        return f"task{self.task_id}-{self.task_name}"


def resolve_task(spec: str | int | None) -> SceneTaskSpec:
    """Normalize a human task spec into a SceneTaskSpec.

    Accepts:
      None / "play" / "all"            -> play (all skills; the default training set)
      1..5 / "task3" / "3" / a name    -> eval task (goal-conditioned)
      "default"                        -> eval task 2
      "cube"/"button"/"drawer"/"window" -> single collection subtask (skill filter)
    """
    if spec is None:
        return SceneTaskSpec(kind="play", task_name="play")

    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in ("play", "all", ""):
            return SceneTaskSpec(kind="play", task_name="play")
        if s == "default":
            return _eval_spec(DEFAULT_TASK_ID)
        if s in SCENE_SUBTASKS:
            return SceneTaskSpec(kind="subtask", target_task=s, task_name=s)
        if s.startswith("task"):
            s = s[4:]
        # name -> id
        for tid, name in SCENE_EVAL_TASKS.items():
            if s == name:
                return _eval_spec(tid)
        if s.isdigit():
            return _eval_spec(int(s))
        raise ValueError(f"unknown Scene task '{spec}'. "
                         f"subtasks={list(SCENE_SUBTASKS)}, eval tasks={_pretty_eval()}")

    if isinstance(spec, int):
        return _eval_spec(spec)

    raise TypeError(f"task spec must be str|int|None, got {type(spec)}")


def _eval_spec(task_id: int, render_goal: bool = False) -> SceneTaskSpec:
    if task_id not in SCENE_EVAL_TASKS:
        raise ValueError(f"task_id must be in 1..5, got {task_id}")
    return SceneTaskSpec(
        kind="eval", task_id=task_id, task_name=SCENE_EVAL_TASKS[task_id],
        render_goal=render_goal,
        reset_options={"task_id": task_id, "render_goal": render_goal})


def eval_reset_options(task_id: int = DEFAULT_TASK_ID, render_goal: bool = False) -> dict:
    """Options dict for `env.reset(options=...)` to select an evaluation goal task."""
    return _eval_spec(task_id, render_goal).reset_options


def subtask_filter(target_task: str):
    """Return a predicate `f(target_task_value) -> bool` for keeping only one skill's
    transitions when post-filtering collected play data on the `privileged/target_task`
    column. Handles bytes/str/array-scalar values coming out of the dataset."""
    if target_task not in SCENE_SUBTASKS:
        raise ValueError(f"target_task must be one of {SCENE_SUBTASKS}")

    def keep(value) -> bool:
        if isinstance(value, bytes):
            value = value.decode()
        return str(value) == target_task
    return keep


def ogbench_dataset_name(task_id: int | None = None, visual: bool = True,
                         singletask: bool = False) -> str:
    """Name of the *official* OGBench Scene dataset, for loading pre-collected data via
    `ogbench.make_env_and_datasets(...)` instead of collecting your own.
      visual=True  -> pixel observations ('visual-scene-play-...')
      singletask   -> reward-based single-task variant with a task_id suffix
    """
    base = "visual-scene-play" if visual else "scene-play"
    if singletask:
        tid = task_id or DEFAULT_TASK_ID
        return f"{base}-singletask-task{tid}-v0"
    return f"{base}-v0"


def _pretty_eval() -> str:
    return ", ".join(f"{k}:{v}" for k, v in SCENE_EVAL_TASKS.items())


def describe() -> str:
    lines = ["OGBench Scene — task selection",
             "  collection subtasks (oracle skills): " + ", ".join(SCENE_SUBTASKS),
             "  evaluation tasks (task_id: name):"]
    for tid, name in SCENE_EVAL_TASKS.items():
        default = "   [DEFAULT]" if tid == DEFAULT_TASK_ID else ""
        lines.append(f"    {tid}: {name}{default}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
    print()
    for s in ["play", "drawer", 2, "task4", "put_in_drawer", "default"]:
        spec = resolve_task(s)
        print(f"  resolve_task({s!r:16}) -> kind={spec.kind:8} slug={spec.slug:24} "
              f"reset_options={spec.reset_options}")