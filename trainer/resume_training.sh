#!/bin/bash
cd /Users/vishrutthoutam/projects/le-wm/trainer
export LOCAL_DATASET_DIR=/Users/vishrutthoutam/projects/le-wm/trainer

python -u train_lewm_hpo.py \
    --skip-hpo \
    --lr 1.822e-05 \
    --weight-decay 7.99e-03 \
    --sigreg-weight 0.01084 \
    --warmup-frac 0.01435 \
    --grad-clip 0.794 \
    --run-name lewm_scene_final \
    --out-dir checkpoints/lewm_full \
    --resume-ckpt checkpoints/lewm_full/lewm_scene_final/lewm_scene_final_epoch_60.pt \
    --resume-epoch 60 \
    --epochs 150 \
    >> checkpoints/lewm_full_final2.log 2>&1
