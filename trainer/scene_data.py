"""
scene_data.py — dataset orchestration shared by the trainer (and any probe/eval script).

Wraps `swm.data.load_dataset` for the collected Scene dataset exactly as the reference
`scripts/train/lewm.py` does: an ImageNet image preprocessor for `pixels` plus per-column
normalizers for the non-pixel keys, then a train/val split and DataLoaders. The dataset
yields sequences of length `num_steps = num_preds + history_size` with `frameskip` grouping,
so each item is a dict with `pixels (T,C,H,W)`, `action (T, frameskip*action_dim)`, and any
extra keys requested.

Use the SAME dataset name here that `collect_scene.py` wrote.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class SceneDataConfig:
    name: str = "scene_play_train.lance"     # dataset written by collect_scene.py
    history_size: int = 3                    # wm.history_size (predictor num_frames)
    num_preds: int = 1                       # wm.num_preds
    frameskip: int = 5                       # actions grouped per model step
    keys_to_load: tuple = ("pixels", "action", "proprio", "state")
    keys_to_cache: tuple = ("action", "proprio", "state")
    img_size: int = 224
    batch_size: int = 128
    num_workers: int = 6
    train_split: float = 0.9
    seed: int = 3072

    @property
    def num_steps(self) -> int:
        return self.num_preds + self.history_size


def get_img_preprocessor(source="pixels", target="pixels", img_size=224):
    """ImageNet normalize + resize, identical to the reference trainer."""
    from stable_pretraining import data as dt
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


def build_dataset(cfg: SceneDataConfig):
    """Load the swm dataset and attach the transform pipeline. Returns (dataset, action_dim)
    where action_dim is the RAW per-step action dim (multiply by frameskip for the encoder)."""
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from stable_worldmodel.data import column_normalizer as get_column_normalizer

    local_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    # If LOCAL_DATASET_DIR is set, resolve the dataset name to an absolute path;
    # swm.data.load_dataset's cache_dir adds a 'datasets/' subfolder which
    # doesn't match our on-disk layout.
    dataset_name = (
        os.path.join(local_dir, cfg.name) if local_dir else cfg.name
    )
    keys = _available_keys(swm, cfg, dataset_name)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None,
        num_steps=cfg.num_steps, frameskip=cfg.frameskip,
        keys_to_load=list(keys),
        keys_to_cache=[k for k in cfg.keys_to_cache if k in keys],
    )

    transforms = [get_img_preprocessor("pixels", "pixels", cfg.img_size)]
    for col in keys:
        if col.startswith("pixels"):
            continue
        transforms.append(get_column_normalizer(dataset, col, col))
    dataset.transform = spt.data.transforms.Compose(*transforms)

    action_dim = dataset.get_dim("action")
    return dataset, action_dim


def build_dataloaders(cfg: SceneDataConfig):
    """(train_loader, val_loader, dataset, action_input_dim) — action_input_dim already
    multiplied by frameskip (the encoder's Embedder.input_dim)."""
    import torch
    import stable_pretraining as spt

    dataset, action_dim = build_dataset(cfg)
    action_input_dim = cfg.frameskip * action_dim

    gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=gen)

    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                     drop_last=True, persistent_workers=cfg.num_workers > 0,
                     pin_memory=True)
    train = torch.utils.data.DataLoader(train_set, shuffle=True, generator=gen, **loader_kw)
    val_kw = {**loader_kw, "drop_last": False}
    val = torch.utils.data.DataLoader(val_set, shuffle=False, **val_kw)
    return train, val, dataset, action_input_dim


def _available_keys(swm, cfg, dataset_path: str) -> list[str]:
    """Intersect requested keys with what the dataset actually stored. `pixels` and `action`
    are mandatory; extra keys (proprio/state/privileged/*) are dropped with a warning if the
    collected dataset lacks them, so training never crashes on a missing optional column."""
    requested = list(cfg.keys_to_load)
    # Probe the actual column names from the lance file directly.
    present = None
    try:
        ds_probe = swm.data.load_dataset(dataset_path, transform=None, num_steps=1, frameskip=1,
                                         keys_to_load=None)
        sample = ds_probe[0]
        present = set(sample.keys())
    except Exception:  # noqa: BLE001
        pass
    if present is None:
        return requested
    keys, missing = [], []
    for k in requested:
        (keys if k in present else missing).append(k)
    if missing:
        print(f"[scene_data] dropping missing keys {missing}; using {keys}")
    for req in ("pixels", "action"):
        if req not in keys:
            raise KeyError(f"dataset '{cfg.name}' is missing required key '{req}'")
    return keys