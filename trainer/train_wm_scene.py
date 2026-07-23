"""
train_wm_scene.py — train DINO-WM or TDWM on OGBench Scene.

Wraps the training_step() in models_wm.py (DINOWM / TDWM) into a minimal loop
identical in structure to train_lewm_scene.py: AdamW + linear-warmup cosine schedule,
val loss, per-epoch checkpoints.  LeWM uses train_lewm_scene.py instead.

Run
---
  python train_wm_scene.py --model dinowm --dataset scene_test_small.lance \
      --epochs 2 --batch-size 16 --num-workers 0 --run-name dinowm_test

  python train_wm_scene.py --model tdwm --dataset scene_test_small.lance \
      --epochs 2 --batch-size 16 --num-workers 0 --run-name tdwm_test
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from models_wm import build_model
from scene_data import SceneDataConfig, build_dataloaders


def make_scheduler(optimizer, total_steps, warmup_frac=0.01):
    warmup = max(1, int(warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def validate(model, loader, device, max_batches=30):
    model.eval()
    tot = n = 0.0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch["action"] = torch.nan_to_num(batch.get("action", torch.zeros(1)), 0.0)
        loss, _ = model.training_step(batch)
        tot += float(loss); n += 1
    model.train()
    return tot / max(1, n)


def save_checkpoint(model, run_dir: Path, run_name: str, epoch: int):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{run_name}_epoch_{epoch}.pt"
    torch.save(model.state_dict(), path)
    return path


def main():
    ap = argparse.ArgumentParser(description="Train DINO-WM or TDWM on OGBench Scene")
    ap.add_argument("--model", choices=["dinowm", "tdwm"], required=True)
    # data
    ap.add_argument("--dataset", default="scene_test_small.lance")
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--num-preds", type=int, default=1)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--train-split", type=float, default=0.9)
    # model
    ap.add_argument("--embed-dim", type=int, default=192)
    ap.add_argument("--patch-size", type=int, default=14)
    ap.add_argument("--encoder-scale", default="tiny")
    ap.add_argument("--dino-name", default="facebook/dinov2-small")
    # optim
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    # io
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=1)
    args = ap.parse_args()

    run_name = args.run_name or f"{args.model}_scene"
    torch.manual_seed(args.seed)
    device = (torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if torch.backends.mps.is_available() else
              torch.device("cpu"))
    print(f"[train] model={args.model}  device={device}")

    dcfg = SceneDataConfig(
        name=args.dataset, history_size=args.history_size, num_preds=args.num_preds,
        frameskip=args.frameskip, img_size=args.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, train_split=args.train_split, seed=args.seed)
    train_loader, val_loader, _, action_input_dim = build_dataloaders(dcfg)
    print(f"[train] action_input_dim={action_input_dim}  batches/epoch={len(train_loader)}")

    model = build_model(
        args.model, action_input_dim, embed_dim=args.embed_dim, img_size=args.img_size,
        patch_size=args.patch_size, encoder_scale=args.encoder_scale,
        dino_name=args.dino_name, history_size=args.history_size,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[train] trainable params: {n_params:.1f}M")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    sched = make_scheduler(opt, total_steps)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.precision]
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "fp16" and use_amp)

    run_dir = Path(args.out_dir) / run_name
    print(f"[train] {args.epochs} epochs × {len(train_loader)} steps = {total_steps} total")
    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            batch["action"] = torch.nan_to_num(batch.get("action", torch.zeros(1)), 0.0)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    loss, logs = model.training_step(batch)
            else:
                loss, logs = model.training_step(batch)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            if step % args.log_every == 0:
                log_str = "  ".join(f"{k}={v:.4f}" for k, v in logs.items())
                print(f"  e{epoch:03d} s{step:06d} lr={sched.get_last_lr()[0]:.2e} "
                      f"loss={float(loss):.4f}  {log_str}")
            step += 1

        val = validate(model, val_loader, device)
        print(f"[val] epoch {epoch:03d}: loss={val:.4f}")
        if (epoch + 1) % args.ckpt_every == 0 or (epoch + 1) == args.epochs:
            p = save_checkpoint(model, run_dir, run_name, epoch + 1)
            print(f"[ckpt] saved → {p}")

    print("[train] done.")


if __name__ == "__main__":
    main()
