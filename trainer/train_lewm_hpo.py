"""
train_lewm_hpo.py — Bayesian hyperparameter optimisation + full training for LeWM on OGBScene.

Pipeline
--------
  Phase 1 (HPO): Optuna TPE search over learning rate, SIGReg weight, weight decay, warmup
                 fraction and gradient clip.  Each trial trains for up to --hpo-epochs epochs
                 (default 20), with early stopping (patience 5) and Optuna median-pruning to
                 kill bad trials fast.

  Phase 2 (full): Re-train from scratch using the best hyperparameters found in Phase 1 for
                  up to --epochs epochs (default 150), with a longer early-stopping patience
                  (default 15) and divergence detection.

Run
---
  LOCAL_DATASET_DIR=$(pwd) python train_lewm_hpo.py \
      --dataset scene_train_500.lance \
      --hpo-trials 25 --hpo-epochs 20 \
      --epochs 150 \
      --out-dir checkpoints/lewm_full \
      --run-name lewm_scene_full

Outputs
-------
  checkpoints/lewm_full/hpo_study.db          -- Optuna SQLite journal (resumable)
  checkpoints/lewm_full/<run-name>_best.pt    -- checkpoint after best HPO trial
  checkpoints/lewm_full/<run-name>_epoch_N.pt -- full-train checkpoints every --ckpt-every epochs
"""
from __future__ import annotations

import argparse
import math
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import scene_tasks
from scene_data import SceneDataConfig, build_dataloaders

# ── model construction ─────────────────────────────────────────────────────────
def build_lewm(action_input_dim: int, embed_dim: int, img_size: int,
               patch_size: int, encoder_scale: str):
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


# ── loss ───────────────────────────────────────────────────────────────────────
def lejepa_step(model, sigreg, batch, history_size, num_preds, sigreg_weight, device):
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    out = model.encode(batch)
    emb = out["emb"]           # (B, T, D)
    act_emb = out["act_emb"]

    ctx_emb = emb[:, :history_size]
    ctx_act = act_emb[:, :history_size]
    tgt_emb = emb[:, num_preds:]
    pred_emb = model.predict(ctx_emb, ctx_act)

    pred_loss = (pred_emb - tgt_emb).pow(2).mean()
    sigreg_loss = sigreg(emb.transpose(0, 1))
    loss = pred_loss + sigreg_weight * sigreg_loss
    return loss, pred_loss.detach(), sigreg_loss.detach()


# ── lr schedule: linear warmup + cosine decay ─────────────────────────────────
def make_scheduler(optimizer, total_steps, warmup_frac=0.05):
    warmup = max(1, int(warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── early stopping ─────────────────────────────────────────────────────────────
class EarlyStopping:
    """Tracks validation loss and signals when to stop.

    Stops if:
      - val loss hasn't improved by more than min_delta (relative) for patience epochs, OR
      - val loss is NaN or diverges above diverge_factor × baseline.
    """
    def __init__(self, patience: int = 10, min_delta: float = 1e-3,
                 diverge_factor: float = 5.0):
        self.patience = patience
        self.min_delta = min_delta
        self.diverge_factor = diverge_factor
        self.best = float("inf")
        self.baseline = None
        self.counter = 0
        self.best_epoch = -1

    def step(self, val_loss: float, epoch: int) -> tuple[bool, str]:
        """Return (should_stop, reason).  should_stop=False means keep training."""
        if math.isnan(val_loss) or math.isinf(val_loss):
            return True, f"diverged (loss={val_loss:.4f})"

        if self.baseline is None:
            self.baseline = val_loss

        if val_loss > self.diverge_factor * self.baseline:
            return True, (f"diverged: {val_loss:.4f} > "
                          f"{self.diverge_factor}×baseline={self.baseline:.4f}")

        # improvement = relative drop from best (handle uninitialized best=inf)
        improvement = 1.0 if math.isinf(self.best) else \
            (self.best - val_loss) / max(1e-8, abs(self.best))
        if improvement > self.min_delta:
            self.best = val_loss
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            return True, (f"plateau: no >{self.min_delta*100:.1f}% improvement "
                          f"for {self.patience} epochs (best={self.best:.4f} @ ep{self.best_epoch})")
        return False, ""


# ── validation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, sigreg, loader, hs, npred, w, device, max_batches=60):
    model.eval()
    tot = n = 0.0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        loss, _, _ = lejepa_step(model, sigreg, batch, hs, npred, w, device)
        tot += float(loss); n += 1
    model.train()
    return tot / max(1, n)


# ── checkpoint ────────────────────────────────────────────────────────────────
def save_checkpoint(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


# ── one training run (used by both HPO trials and final training) ──────────────
def train_run(
    hp: dict,
    train_loader,
    val_loader,
    action_input_dim: int,
    args,
    device,
    max_epochs: int,
    patience: int,
    ckpt_path: Path | None = None,
    trial=None,           # optuna Trial for pruning (optional)
    verbose: bool = True,
):
    """Train LeWM with the given hyperparameters. Returns best val loss."""
    model = build_lewm(action_input_dim, args.embed_dim, args.img_size,
                       args.patch_size, args.encoder_scale).to(device)
    sigreg = build_sigreg(args.sigreg_knots, args.sigreg_proj).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=hp["lr"],
        weight_decay=hp["weight_decay"],
    )
    total_steps = max_epochs * len(train_loader)
    sched = make_scheduler(opt, total_steps, warmup_frac=hp["warmup_frac"])

    stopper = EarlyStopping(patience=patience, min_delta=hp.get("min_delta", 1e-3),
                            diverge_factor=5.0)

    best_val = float("inf")
    best_state = None

    model.train()
    step = 0
    for epoch in range(max_epochs):
        ep_loss = ep_n = 0.0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            loss, pl, sl = lejepa_step(
                model, sigreg, batch, args.history_size, args.num_preds,
                hp["sigreg_weight"], device,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"])
            opt.step()
            sched.step()
            ep_loss += loss.detach().item(); ep_n += 1
            step += 1

        train_loss = ep_loss / max(1, ep_n)
        val_loss = validate(model, sigreg, val_loader, args.history_size,
                            args.num_preds, hp["sigreg_weight"], device)

        if verbose:
            lr_now = sched.get_last_lr()[0]
            print(f"  e{epoch+1:03d}/{max_epochs} lr={lr_now:.2e}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}"
                  + ("  ★" if val_loss < best_val else ""), flush=True)

        # Optuna intermediate reporting + pruning
        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                if verbose:
                    print(f"  [optuna] pruned at epoch {epoch+1}")
                raise __import__("optuna").exceptions.TrialPruned()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        should_stop, reason = stopper.step(val_loss, epoch)
        if should_stop:
            if verbose:
                print(f"  [stop] {reason}")
            break

    # Save best checkpoint if requested
    if ckpt_path is not None and best_state is not None:
        model.load_state_dict(best_state)
        save_checkpoint(model, ckpt_path)
        if verbose:
            print(f"  [ckpt] saved best model → {ckpt_path}")

    return best_val


# ── HPO with Optuna ───────────────────────────────────────────────────────────
def run_hpo(args, train_loader, val_loader, action_input_dim, device, out_dir: Path):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    db_path = out_dir / "hpo_study.db"
    study = optuna.create_study(
        direction="minimize",
        study_name="lewm_scene_hpo",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    def objective(trial):
        hp = {
            "lr":            trial.suggest_float("lr", 5e-6, 5e-4, log=True),
            "weight_decay":  trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True),
            "sigreg_weight": trial.suggest_float("sigreg_weight", 0.01, 0.5, log=True),
            "warmup_frac":   trial.suggest_float("warmup_frac", 0.01, 0.15),
            "grad_clip":     trial.suggest_float("grad_clip", 0.3, 5.0, log=True),
            "min_delta":     1e-3,
        }
        print(f"\n[HPO] trial {trial.number}: lr={hp['lr']:.2e}  wd={hp['weight_decay']:.2e}  "
              f"srw={hp['sigreg_weight']:.3f}  wm={hp['warmup_frac']:.3f}  gc={hp['grad_clip']:.2f}")
        val = train_run(
            hp, train_loader, val_loader, action_input_dim, args, device,
            max_epochs=args.hpo_epochs, patience=5, trial=trial, verbose=True,
        )
        print(f"  → trial {trial.number} best_val={val:.4f}")
        return val

    print(f"\n{'='*70}")
    print(f"[HPO] Optuna TPE search: {args.hpo_trials} trials × up to {args.hpo_epochs} epochs")
    print(f"[HPO] Results DB: {db_path}")
    print(f"{'='*70}")
    study.optimize(objective, n_trials=args.hpo_trials, show_progress_bar=False)

    best = study.best_trial
    print(f"\n{'='*70}")
    print(f"[HPO] Best trial #{best.number}: val_loss={best.value:.4f}")
    print(f"[HPO] Best hyperparameters:")
    for k, v in best.params.items():
        print(f"       {k:20s} = {v}")
    print(f"{'='*70}\n")
    return best.params


# ── full training with best HP ─────────────────────────────────────────────────
def run_full_training(best_hp, args, train_loader, val_loader, action_input_dim,
                      device, out_dir: Path):
    print(f"\n{'='*70}")
    print(f"[FULL] Training with best hyperparameters for up to {args.epochs} epochs")
    print(f"[FULL] Early stopping: patience={args.patience}, min_delta=0.1%")
    print(f"{'='*70}")

    hp = dict(best_hp, min_delta=1e-3)
    ckpt_dir = out_dir / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_epoch = getattr(args, "resume_epoch", 0)

    # ── rebuild with best HP ──────────────────────────────────────────────────
    model = build_lewm(action_input_dim, args.embed_dim, args.img_size,
                       args.patch_size, args.encoder_scale).to(device)
    sigreg = build_sigreg(args.sigreg_knots, args.sigreg_proj).to(device)

    # ── optional resume from checkpoint ──────────────────────────────────────
    if getattr(args, "resume_ckpt", None):
        sd = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"[resume] loaded weights from {args.resume_ckpt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    total_steps = args.epochs * len(train_loader)
    sched = make_scheduler(opt, total_steps, warmup_frac=hp["warmup_frac"])

    # Pre-advance scheduler so LR continues from where it left off
    if resume_epoch > 0:
        skip_steps = resume_epoch * len(train_loader)
        for _ in range(skip_steps):
            sched.step()
        print(f"[resume] scheduler advanced to step {skip_steps}  "
              f"lr={sched.get_last_lr()[0]:.2e}", flush=True)

    stopper = EarlyStopping(patience=args.patience, min_delta=hp["min_delta"],
                            diverge_factor=5.0)

    best_val = float("inf")
    best_state = None
    history: list[dict] = []

    model.train()
    step = resume_epoch * len(train_loader)
    for epoch in range(resume_epoch, args.epochs):
        ep_loss = ep_n = 0.0
        for batch_i, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            loss, pl, sl = lejepa_step(
                model, sigreg, batch, args.history_size, args.num_preds,
                hp["sigreg_weight"], device,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"])
            opt.step()
            sched.step()
            ep_loss += loss.detach().item(); ep_n += 1

            if step % args.log_every == 0:
                print(f"    s{step:06d} lr={sched.get_last_lr()[0]:.2e}  "
                      f"loss={loss.detach().item():.4f}  pred={pl.item():.4f}  "
                      f"sigreg={sl.item():.4f}", flush=True)
            step += 1

        train_loss = ep_loss / max(1, ep_n)
        val_loss = validate(model, sigreg, val_loader, args.history_size,
                            args.num_preds, hp["sigreg_weight"], device)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        record = {"epoch": epoch + 1, "train": train_loss, "val": val_loss}
        history.append(record)

        print(f"[val] e{epoch+1:03d}/{args.epochs}  train={train_loss:.4f}  "
              f"val={val_loss:.4f}{'  ★ best' if is_best else ''}", flush=True)

        # Save best immediately so it survives any interruption
        if is_best and best_state is not None:
            best_path = out_dir / f"{args.run_name}_best.pt"
            model.load_state_dict(best_state)
            save_checkpoint(model, best_path)
            model.train()
            print(f"  [best] saved → {best_path.name}  (val={best_val:.4f})", flush=True)

        # Periodic checkpoint (raw state_dict)
        if (epoch + 1) % args.ckpt_every == 0:
            ep_ckpt = ckpt_dir / f"{args.run_name}_epoch_{epoch+1}.pt"
            save_checkpoint(model, ep_ckpt)
            print(f"  [ckpt] saved → {ep_ckpt.name}", flush=True)

        should_stop, reason = stopper.step(val_loss, epoch)
        if should_stop:
            print(f"\n[stop] {reason}", flush=True)
            break

    # Summary
    print(f"\n{'='*70}")
    print(f"[FULL] Training complete.")
    print(f"[FULL] Best val loss: {best_val:.4f} @ epoch {stopper.best_epoch + 1}")
    print(f"[FULL] Total epochs trained: {len(history)}")
    val_hist = [h["val"] for h in history]
    if len(val_hist) > 5:
        print(f"[FULL] Val loss trend (last 5 epochs): "
              + "  ".join(f"{v:.4f}" for v in val_hist[-5:]))
    print(f"{'='*70}\n", flush=True)
    return best_val, history


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="HPO (Optuna TPE) + full training for LeWM on OGBScene"
    )
    # data
    ap.add_argument("--dataset", default="scene_train_500.lance",
                    help="Dataset for full training phase")
    ap.add_argument("--hpo-dataset", default=None,
                    help="Smaller dataset to use during HPO trials (faster iteration). "
                         "Defaults to --dataset if unset.")
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--num-preds", type=int, default=1)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--train-split", type=float, default=0.9)
    # model architecture (fixed across HPO)
    ap.add_argument("--embed-dim", type=int, default=192)
    ap.add_argument("--patch-size", type=int, default=14)
    ap.add_argument("--encoder-scale", default="tiny")
    ap.add_argument("--sigreg-knots", type=int, default=17)
    ap.add_argument("--sigreg-proj", type=int, default=1024)
    # HPO phase
    ap.add_argument("--hpo-trials", type=int, default=25,
                    help="Number of Optuna trials for hyperparameter search")
    ap.add_argument("--hpo-epochs", type=int, default=20,
                    help="Max epochs per HPO trial (short budget for fast search)")
    ap.add_argument("--skip-hpo", action="store_true",
                    help="Skip HPO and use --lr/--sigreg-weight/etc. directly")
    # fixed HP (used when --skip-hpo or as defaults before HPO overwrites)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--sigreg-weight", type=float, default=0.09)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    # full training phase
    ap.add_argument("--epochs", type=int, default=150,
                    help="Max epochs for full training run")
    ap.add_argument("--patience", type=int, default=15,
                    help="Early stopping patience (epochs without improvement)")
    # io
    ap.add_argument("--run-name", default="lewm_scene_full")
    ap.add_argument("--out-dir", default="checkpoints/lewm_full")
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--resume-ckpt", default=None,
                    help="Path to a .pt checkpoint to resume from")
    ap.add_argument("--resume-epoch", type=int, default=0,
                    help="Epoch the checkpoint was saved at (used to advance the LR schedule)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps") if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print(f"[init] device={device}  dataset={args.dataset}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── HPO data (smaller dataset for fast iteration) ─────────────────────────
    hpo_dataset = args.hpo_dataset or args.dataset
    hpo_dcfg = SceneDataConfig(
        name=hpo_dataset, history_size=args.history_size, num_preds=args.num_preds,
        frameskip=args.frameskip, img_size=args.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, train_split=args.train_split, seed=args.seed,
    )
    hpo_train, hpo_val, _, action_input_dim = build_dataloaders(hpo_dcfg)
    print(f"[data/hpo] dataset={hpo_dataset}  "
          f"train={len(hpo_train.dataset)}  val={len(hpo_val.dataset)}  "
          f"steps/epoch={len(hpo_train)}  action_dim={action_input_dim}")

    # ── full-training data ────────────────────────────────────────────────────
    if args.hpo_dataset and args.hpo_dataset != args.dataset:
        full_dcfg = SceneDataConfig(
            name=args.dataset, history_size=args.history_size, num_preds=args.num_preds,
            frameskip=args.frameskip, img_size=args.img_size, batch_size=args.batch_size,
            num_workers=args.num_workers, train_split=args.train_split, seed=args.seed,
        )
        full_train, full_val, _, _ = build_dataloaders(full_dcfg)
        print(f"[data/full] dataset={args.dataset}  "
              f"train={len(full_train.dataset)}  val={len(full_val.dataset)}  "
              f"steps/epoch={len(full_train)}")
    else:
        full_train, full_val = hpo_train, hpo_val

    # ── HPO phase ─────────────────────────────────────────────────────────────
    if args.skip_hpo:
        best_hp = {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "sigreg_weight": args.sigreg_weight,
            "warmup_frac": args.warmup_frac,
            "grad_clip": args.grad_clip,
        }
        print(f"[HPO] skipped — using fixed hyperparameters:")
        for k, v in best_hp.items():
            print(f"      {k:20s} = {v}")
    else:
        best_hp = run_hpo(args, hpo_train, hpo_val, action_input_dim, device, out_dir)

    # ── full training phase (on the larger dataset) ───────────────────────────
    best_val, history = run_full_training(
        best_hp, args, full_train, full_val, action_input_dim, device, out_dir,
    )

    print(f"[done] Final best val loss: {best_val:.4f}")
    print(f"       Best checkpoint: {out_dir}/{args.run_name}_best.pt")


if __name__ == "__main__":
    main()
