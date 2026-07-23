"""
train_lewm_scene.py — train the LeWM architecture with SIGReg on OGBench Scene.

Self-contained (no Hydra) reimplementation of the reference `scripts/train/lewm.py`, wired to
the Scene dataset collected by `collect_scene.py`. Same architecture, same objective:

    emb, act_emb = model.encode(batch)                    # (B, T, D)
    ctx  = emb[:, :history_size];  ctx_act = act_emb[:, :history_size]
    tgt  = emb[:, num_preds:]                              # next-frame targets
    pred = model.predict(ctx, ctx_act)
    loss = ‖pred − tgt‖²  +  λ · SIGReg(emb)               # λ = sigreg_weight (0.09)

LeWM = frozen-free ViT-tiny encoder + JEPA predictor + action Embedder + BN projectors, and
SIGReg is the isotropic-Gaussian anti-collapse regularizer. The only Scene-specific change
vs. PushT is the action dimension (Scene = 5 → encoder input = frameskip·5 = 25), inferred
automatically from the dataset.

Run
---
  MUJOCO_GL=egl python train_lewm_scene.py \
      --dataset scene_play_train.lance --epochs 100 --batch-size 128 \
      --run-name lewm_scene --task play

For an *exact* reproduction of the reference training loop (Lightning + spt.Manager), use the
Hydra script instead with the provided `config/data/scene.yaml`:
  python scripts/train/lewm.py data=scene output_model_name=lewm_scene
This file is the transparent, single-process alternative.
"""
from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

import scene_tasks
from scene_data import SceneDataConfig, build_dataloaders


# ── model construction (mirrors config/lewm.yaml) ───────────────────────────────
def build_lewm(action_input_dim: int, embed_dim: int, img_size: int, patch_size: int,
               encoder_scale: str):
    from stable_pretraining.backbone.utils import vit_hf
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Predictor, Embedder, MLP

    encoder = vit_hf(size=encoder_scale, patch_size=patch_size, image_size=img_size,
                     pretrained=False, use_mask_token=False)
    predictor = Predictor(num_frames=3, input_dim=embed_dim, hidden_dim=embed_dim,
                          output_dim=embed_dim, depth=6, heads=16, mlp_dim=2048,
                          dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = Embedder(input_dim=action_input_dim, emb_dim=embed_dim)
    bn = partial(nn.BatchNorm1d)
    projector = MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn)
    pred_proj = MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=bn)
    return LeWM(encoder, predictor, action_encoder, projector, pred_proj)


def build_sigreg(knots: int, num_proj: int):
    from stable_worldmodel.wm.loss import SIGReg
    return SIGReg(knots=knots, num_proj=num_proj)


# ── the LeWM / LeJEPA objective (identical to the reference forward) ─────────────
def lejepa_step(model, sigreg, batch, history_size, num_preds, sigreg_weight, device):
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)   # seq-boundary NaNs → 0

    out = model.encode(batch)
    emb = out["emb"]                      # (B, T, D)
    act_emb = out["act_emb"]

    ctx_emb = emb[:, :history_size]
    ctx_act = act_emb[:, :history_size]
    tgt_emb = emb[:, num_preds:]          # label = next frames
    pred_emb = model.predict(ctx_emb, ctx_act)

    pred_loss = (pred_emb - tgt_emb).pow(2).mean()
    sigreg_loss = sigreg(emb.transpose(0, 1))            # (T, B, D)
    loss = pred_loss + sigreg_weight * sigreg_loss
    return loss, pred_loss.detach(), sigreg_loss.detach()


# ── lr schedule: linear warmup → cosine (matches the reference scheduler) ────────
def make_scheduler(optimizer, total_steps, warmup_frac=0.01):
    warmup = max(1, int(warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(model, run_dir: Path, run_name: str, epoch: int, cfg: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    # portable raw state_dict (loads cleanly into the PushT-style loader with key remap)
    raw = run_dir / f"{run_name}_epoch_{epoch}.pt"
    torch.save(model.state_dict(), raw)
    # best-effort swm-native checkpoint (config-aware), if available
    try:
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(model, run_name=run_name, config=cfg,
                        filename=f"{run_name}_epoch_{epoch}_pretrained.pt")
    except Exception as e:  # noqa: BLE001
        print(f"  [ckpt] save_pretrained unavailable ({e}); saved raw state_dict → {raw.name}")
    return raw


@torch.no_grad()
def validate(model, sigreg, loader, hs, npred, w, device, max_batches=50):
    model.eval()
    tot = n = 0.0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        loss, _, _ = lejepa_step(model, sigreg, batch, hs, npred, w, device)
        tot += float(loss); n += 1
    model.train()
    return tot / max(1, n)


def main():
    ap = argparse.ArgumentParser(description="Train LeWM + SIGReg on OGBench Scene")
    # data
    ap.add_argument("--dataset", default="scene_play_train.lance")
    ap.add_argument("--task", default="play",
                    help="scene_tasks spec: play | cube|button|drawer|window | 1..5 (label only)")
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
    # loss
    ap.add_argument("--sigreg-weight", type=float, default=0.09)
    ap.add_argument("--sigreg-knots", type=int, default=17)
    ap.add_argument("--sigreg-proj", type=int, default=1024)
    # optim
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    # io
    ap.add_argument("--run-name", default="lewm_scene")
    ap.add_argument("--out-dir", default="checkpoints/lewm_scene")
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=1)
    args = ap.parse_args()

    spec = scene_tasks.resolve_task(args.task)
    print(f"[train] Scene task: kind={spec.kind} slug={spec.slug} (dataset={args.dataset})")
    torch.manual_seed(args.seed)
    device = (torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if torch.backends.mps.is_available() else
              torch.device("cpu"))
    print(f"[train] device={device}")

    # data
    dcfg = SceneDataConfig(
        name=args.dataset, history_size=args.history_size, num_preds=args.num_preds,
        frameskip=args.frameskip, img_size=args.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, train_split=args.train_split, seed=args.seed)
    train_loader, val_loader, _, action_input_dim = build_dataloaders(dcfg)
    print(f"[train] action encoder input dim = frameskip·action = {action_input_dim}")

    # model + loss
    model = build_lewm(action_input_dim, args.embed_dim, args.img_size,
                       args.patch_size, args.encoder_scale).to(device)
    sigreg = build_sigreg(args.sigreg_knots, args.sigreg_proj).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[train] LeWM params: {n_params:.1f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    sched = make_scheduler(opt, total_steps)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.precision]
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "fp16" and use_amp)

    run_dir = Path(args.out_dir)
    cfg_dump = vars(args) | {"action_input_dim": action_input_dim, "num_steps": dcfg.num_steps}

    print(f"[train] {args.epochs} epochs × {len(train_loader)} steps = {total_steps} steps")
    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    loss, pl, sl = lejepa_step(model, sigreg, batch, args.history_size,
                                               args.num_preds, args.sigreg_weight, device)
            else:
                loss, pl, sl = lejepa_step(model, sigreg, batch, args.history_size,
                                           args.num_preds, args.sigreg_weight, device)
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
                print(f"  e{epoch:03d} s{step:06d} lr={sched.get_last_lr()[0]:.2e} "
                      f"loss={float(loss):.4f} pred={float(pl):.4f} sigreg={float(sl):.4f}")
            step += 1

        val = validate(model, sigreg, val_loader, args.history_size, args.num_preds,
                       args.sigreg_weight, device)
        print(f"[val] epoch {epoch:03d}: loss={val:.4f}")
        if (epoch + 1) % args.ckpt_every == 0 or (epoch + 1) == args.epochs:
            p = save_checkpoint(model, run_dir, args.run_name, epoch + 1, cfg_dump)
            print(f"[ckpt] saved → {p}")

    print("[train] done.")


if __name__ == "__main__":
    main()