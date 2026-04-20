"""
Fine-tuning SwinUNETR with VoCo Pre-trained weights on BraTS2020.

The backbone (SwinViT) is initialised from the VoCo checkpoint;
the segmentation decoder is randomly initialised.

Segmentation output: 3-channel sigmoid  (WT, TC, ET)
Loss               : DiceCELoss (MONAI)
Metric             : Dice per channel, averaged with sliding-window inference

Usage:
    python train_finetune.py \\
        --data_dir  /path/to/BraTS2020/TrainingData \\
        --pretrained_checkpoint ./runs/pretrain/voco_pretrained.pt \\
        --logdir    ./runs/finetune \\
        --max_epochs 300 \\
        --roi_size  128
"""

import argparse
import os
import shutil
import time

import numpy as np
import torch
import torch.optim as optim
from functools import partial
from torch.cuda.amp import GradScaler, autocast

from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference
from monai.transforms import Activations, AsDiscrete
from monai.utils import MetricReduction

from data.brats import get_finetune_loaders
from models.voco_head import extract_backbone_weights
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from utils.utils import AverageMeter, get_logger, save_checkpoint


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune SwinUNETR (VoCo backbone) on BraTS2020"
    )

    # Data
    parser.add_argument("--data_dir",  required=True)
    parser.add_argument("--logdir",    default="./runs/finetune")
    parser.add_argument("--val_ratio", default=0.2, type=float)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--cache_mode", default="cache",
                        choices=["none", "cache", "persistent"])
    parser.add_argument("--cache_rate", default=1.0, type=float)
    parser.add_argument("--cache_dir", default="./cache")

    # Model
    parser.add_argument("--in_channels",  default=4,  type=int)
    parser.add_argument("--out_channels", default=3,  type=int,
                        help="3 = WT / TC / ET (multi-label)")
    parser.add_argument("--feature_size", default=48, type=int)
    parser.add_argument("--use_checkpoint", default=True)

    # Pre-trained weights
    parser.add_argument("--pretrained_checkpoint", default=None,
                        help="Path to VoCo pre-trained checkpoint "
                             "(voco_pretrained.pt). Leave None for random init.")

    # Training
    parser.add_argument("--max_epochs",    default=300, type=int)
    parser.add_argument("--batch_size",    default=1,   type=int)
    parser.add_argument("--roi_size",      default=128, type=int)
    parser.add_argument("--sw_batch_size", default=4,   type=int,
                        help="Sliding-window inference batch size")
    parser.add_argument("--infer_overlap", default=0.5, type=float)

    # Optimiser
    parser.add_argument("--lr",            default=1e-4,  type=float)
    parser.add_argument("--weight_decay",  default=1e-5,  type=float)
    parser.add_argument("--warmup_epochs", default=30,    type=int)
    parser.add_argument("--val_every",     default=10,    type=int)

    # Misc
    parser.add_argument("--resume", default=None)
    parser.add_argument("--amp",    default=True)
    parser.add_argument("--seed",   default=42, type=int)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, loss_func, scaler, args, epoch):
    model.train()
    run_loss = AverageMeter()
    t0 = time.time()

    for idx, batch in enumerate(loader):
        image  = batch["image"].cuda(non_blocking=True)
        target = batch["label"].cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=args.amp):
            logits = model(image)
            loss   = loss_func(logits, target)

        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        run_loss.update(loss.item())

    return run_loss.avg


# ---------------------------------------------------------------------------
# Validation epoch
# ---------------------------------------------------------------------------

def val_epoch(model, loader, dice_metric, post_sigmoid,
              post_pred, model_inferer, args):
    model.eval()
    dice_metric.reset()

    with torch.no_grad():
        for batch in loader:
            image  = batch["image"].cuda(non_blocking=True)
            target = batch["label"].cuda(non_blocking=True)

            with autocast(enabled=args.amp):
                logits = model_inferer(image)

            # Post-process: decollate batch → apply transforms per sample
            preds   = [post_pred(post_sigmoid(o)) for o in logits]
            targets = [t for t in target]

            dice_metric(y_pred=preds, y=targets)

    mean_dice, _ = dice_metric.aggregate()
    dice_metric.reset()

    # mean_dice: shape [3] → WT, TC, ET
    if mean_dice.ndim > 0:
        per_class = mean_dice.cpu().numpy()
    else:
        per_class = np.array([mean_dice.item()] * 3)

    return per_class


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    logger = get_logger("finetune")
    os.makedirs(args.logdir, exist_ok=True)

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

    # ---- Model ----
    model = SwinUNETR(
        img_size=(args.roi_size,) * 3,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=args.use_checkpoint,
    ).cuda()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"SwinUNETR parameters: {n_params:,}")

    # ---- Load VoCo pre-trained backbone ----
    if args.pretrained_checkpoint and os.path.isfile(args.pretrained_checkpoint):
        voco_ckpt = torch.load(args.pretrained_checkpoint, map_location="cpu")
        voco_sd   = voco_ckpt.get("state_dict", voco_ckpt)
        backbone_weights = extract_backbone_weights(voco_sd)

        missing, unexpected = model.load_state_dict(backbone_weights, strict=False)
        logger.info(
            f"Loaded VoCo backbone from {args.pretrained_checkpoint}  "
            f"({len(backbone_weights)} keys mapped)\n"
            f"  missing={len(missing)}  unexpected={len(unexpected)}"
        )
    else:
        logger.info("No pre-trained checkpoint → training from scratch (random init)")

    # ---- Loss / metrics ----
    # Multi-label → sigmoid (not softmax)
    loss_func = DiceLoss(sigmoid=True, smooth_nr=0.0, smooth_dr=1e-6,
                          include_background=True, reduction="mean")

    # For DiceMetric, we use post-processed binary predictions
    dice_metric = DiceMetric(include_background=True,
                              reduction=MetricReduction.MEAN_BATCH,
                              get_not_nans=True)
    post_sigmoid = Activations(sigmoid=True)
    post_pred    = AsDiscrete(threshold=0.5)

    # Sliding window inferer
    model_inferer = partial(
        sliding_window_inference,
        roi_size   = (args.roi_size,) * 3,
        sw_batch_size = args.sw_batch_size,
        predictor  = model,
        overlap    = args.infer_overlap,
    )

    # ---- Optimiser + scheduler ----
    optimizer = optim.AdamW(model.parameters(),
                             lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
    )
    scaler = GradScaler(enabled=args.amp)

    # ---- Resume ----
    start_epoch = 0
    best_mean   = 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_mean   = ckpt.get("best_acc", 0.0)
        logger.info(f"Resumed from {args.resume}")

    # ---- Data ----
    train_loader, val_loader = get_finetune_loaders(args)

    # ---- Main loop ----
    logger.info(
        f"Fine-tuning for {args.max_epochs} epochs  "
        f"(val every {args.val_every}) | cache={args.cache_mode}"
    )

    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, loss_func, scaler, args, epoch
        )
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch+1:4d}/{args.max_epochs} | "
            f"train_loss={train_loss:.4f} | lr={lr:.2e} | "
            f"time={time.time()-t0:.1f}s"
        )

        # ---- Validation ----
        if (epoch + 1) % args.val_every == 0:
            per_class = val_epoch(
                model, val_loader, dice_metric,
                post_sigmoid, post_pred, model_inferer, args
            )
            mean_dice = per_class.mean()
            logger.info(
                f"  Val Dice → WT={per_class[0]:.4f}  "
                f"TC={per_class[1]:.4f}  ET={per_class[2]:.4f}  "
                f"mean={mean_dice:.4f}"
            )

            # Save latest
            save_checkpoint(
                {"epoch": epoch + 1, "state_dict": model.state_dict(),
                 "best_acc": best_mean,
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict()},
                os.path.join(args.logdir, "model_latest.pt")
            )

            # Save best
            if mean_dice > best_mean:
                best_mean = mean_dice
                shutil.copy(
                    os.path.join(args.logdir, "model_latest.pt"),
                    os.path.join(args.logdir, "model_best.pt")
                )
                logger.info(f"  *** New best mean Dice = {best_mean:.4f} ***")

    logger.info(f"Fine-tuning done.  Best mean Dice = {best_mean:.4f}")
    logger.info(f"Best model saved at {os.path.join(args.logdir, 'model_best.pt')}")


if __name__ == "__main__":
    main()
