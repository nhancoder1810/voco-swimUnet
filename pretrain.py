"""
VoCo Pre-training on BraTS2020 3D MRI data.

This script trains the VoCo self-supervised model on the BraTS2020 training
set (images only, labels ignored).  The backbone weights are saved and can
later be loaded into SwinUNETR for supervised fine-tuning.

Usage:
    python pretrain.py --data_dir /path/to/BraTS2020/TrainingData \\
                       --logdir ./runs/pretrain \\
                       --num_steps 50000 \\
                       --batch_size 2 \\
                       --sw_batch_size 4 \\
                       --roi_size 64
"""

import argparse
import os
import time

import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

from data.brats import get_pretrain_loader
from models.voco_head import VoCoHead
from optimizers.lr_scheduler import WarmupCosineSchedule
from utils.utils import AverageMeter, get_logger, save_checkpoint


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="VoCo Pre-training on BraTS2020")

    # Data
    parser.add_argument("--data_dir", required=True,
                        help="Root directory of BraTS2020 training data")
    parser.add_argument("--logdir", default="./runs/pretrain",
                        help="Directory to save checkpoints and logs")
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--cache_mode", default="persistent",
                        choices=["none", "cache", "persistent"],
                        help="MONAI dataset cache mode for faster repeated reads")
    parser.add_argument("--cache_rate", default=1.0, type=float,
                        help="RAM cache fraction when cache_mode=cache")
    parser.add_argument("--cache_dir", default="./cache",
                        help="Cache directory when cache_mode=persistent")

    # Training schedule
    parser.add_argument("--num_steps",    default=50000, type=int,
                        help="Total training iterations")
    parser.add_argument("--warmup_steps", default=2000,  type=int)
    parser.add_argument("--eval_num",     default=500,   type=int,
                        help="Save checkpoint every N steps")
    parser.add_argument("--batch_size",   default=2, type=int)

    # VoCo / model
    parser.add_argument("--in_channels",       default=4,    type=int,
                        help="Number of MRI modalities (BraTS=4)")
    parser.add_argument("--feature_size",      default=48,   type=int)
    parser.add_argument("--dropout_path_rate", default=0.0,  type=float)
    parser.add_argument("--use_checkpoint",    default=True,
                        help="Gradient checkpointing to save GPU memory")
    parser.add_argument("--ema_momentum",      default=0.99, type=float)

    # VoCo crop configuration
    parser.add_argument("--roi_size",      default=64, type=int,
                        help="Size of each crop (cube side length)")
    parser.add_argument("--n_base_crops",  default=8,  type=int,
                        help="Number of base crops (must be a perfect cube)")
    parser.add_argument("--sw_batch_size", default=4,  type=int,
                        help="Number of random query crops per patient")

    # Optimiser
    parser.add_argument("--lr",           default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=0.05, type=float)
    parser.add_argument("--grad_clip",    default=1.0,  type=float)

    # Misc
    parser.add_argument("--resume", default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--amp",    default=True,
                        help="Use automatic mixed precision")
    parser.add_argument("--seed",   default=42, type=int)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# One training iteration
# ---------------------------------------------------------------------------

def train_one_step(model, batch, optimizer, scaler, args):
    """
    Perform one VoCo gradient step.

    batch = (random_crops, position_labels, base_crops)
        random_crops    : [B, SW, C, roi, roi, roi]
        position_labels : [B, SW, K]
        base_crops      : [B, K,  C, roi, roi, roi]
    """
    random_crops, labels, base_crops = batch
    random_crops = random_crops.cuda(non_blocking=True)
    labels       = labels.cuda(non_blocking=True)
    base_crops   = base_crops.cuda(non_blocking=True)

    with autocast(enabled=args.amp):
        pos_loss, neg_loss, base_loss = model(random_crops, labels, base_crops)
        loss = pos_loss + neg_loss + base_loss

    if args.amp:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    optimizer.zero_grad()

    return loss.item(), pos_loss.item(), neg_loss.item(), base_loss.item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.logdir, exist_ok=True)
    logger = get_logger("pretrain")

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

    # ---- Model ----
    model = VoCoHead(
        in_channels=args.in_channels,
        feature_size=args.feature_size,
        dropout_path_rate=args.dropout_path_rate,
        use_checkpoint=args.use_checkpoint,
        ema_momentum=args.ema_momentum,
    ).cuda()

    # ---- Optimiser ----
    optimizer = optim.AdamW(model.parameters(),
                             lr=args.lr, weight_decay=args.weight_decay)
    scheduler = WarmupCosineSchedule(optimizer,
                                      warmup_steps=args.warmup_steps,
                                      t_total=args.num_steps)
    scaler = GradScaler(enabled=args.amp)

    # ---- Resume ----
    global_step = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)
        global_step = ckpt.get("global_step", 0)
        logger.info(f"Resumed from {args.resume} at step {global_step}")

    # ---- Data ----
    train_loader = get_pretrain_loader(args)
    logger.info(f"Pre-training for {args.num_steps} steps  "
                f"| batch={args.batch_size} | roi={args.roi_size} "
                f"| n_base={args.n_base_crops} | sw={args.sw_batch_size} "
                f"| cache={args.cache_mode}")

    # ---- Training loop ----
    run_loss = AverageMeter()
    t0       = time.time()

    model.train()
    data_iter = iter(train_loader)

    while global_step < args.num_steps:
        # Re-create iterator when exhausted
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch     = next(data_iter)

        loss, pos, neg, base = train_one_step(
            model, batch, optimizer, scaler, args
        )
        scheduler.step()
        run_loss.update(loss)
        global_step += 1

        if global_step % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            logger.info(
                f"Step {global_step:6d}/{args.num_steps} | "
                f"loss={run_loss.avg:.4f} "
                f"pos={pos:.4f} neg={neg:.4f} base={base:.4f} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )
            run_loss.reset()
            t0 = time.time()

        # Periodic checkpoint
        if global_step % args.eval_num == 0:
            ckpt_path = os.path.join(args.logdir, f"voco_step{global_step}.pt")
            save_checkpoint(
                {"global_step": global_step,
                 "state_dict": model.state_dict(),
                 "optimizer": optimizer.state_dict()},
                ckpt_path
            )
            logger.info(f"Saved checkpoint → {ckpt_path}")

    # ---- Final save ----
    final_path = os.path.join(args.logdir, "voco_pretrained.pt")
    save_checkpoint(
        {"global_step": global_step,
         "state_dict": model.state_dict()},
        final_path
    )
    logger.info(f"Pre-training finished.  Final weights saved to {final_path}")
    logger.info(
        "Load backbone into SwinUNETR with:\n"
        "  from models.voco_head import extract_backbone_weights\n"
        "  weights = extract_backbone_weights(torch.load(voco_pretrained.pt)['state_dict'])\n"
        "  swin_unetr.load_state_dict(weights, strict=False)"
    )


if __name__ == "__main__":
    main()
