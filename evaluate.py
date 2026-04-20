"""
Evaluate and compare Baseline vs VoCo Fine-tuned models on BraTS2020.

Computes per-class Dice (WT / TC / ET) and Hausdorff Distance 95 on the
validation split and prints a side-by-side comparison table.
Optionally saves a matplotlib figure.

Usage:
    python evaluate.py \\
        --data_dir          /path/to/BraTS2020/TrainingData \\
        --baseline_ckpt     ./runs/baseline/model_best.pt \\
        --finetune_ckpt     ./runs/finetune/model_best.pt \\
        --output_dir        ./runs/results
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from functools import partial
from torch.cuda.amp import autocast

from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference
from monai.transforms import Activations, AsDiscrete
from monai.utils import MetricReduction

from data.brats import get_finetune_loaders
from utils.utils import get_logger


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Baseline vs VoCo Fine-tuned on BraTS2020"
    )
    parser.add_argument("--data_dir",      required=True)
    parser.add_argument("--baseline_ckpt", required=True,
                        help="best checkpoint from train_baseline.py")
    parser.add_argument("--finetune_ckpt", required=True,
                        help="best checkpoint from train_finetune.py")
    parser.add_argument("--output_dir",    default="./runs/results")
    parser.add_argument("--val_ratio",     default=0.2, type=float)
    parser.add_argument("--num_workers",   default=2,   type=int)
    parser.add_argument("--cache_mode", default="cache",
                        choices=["none", "cache", "persistent"])
    parser.add_argument("--cache_rate", default=1.0, type=float)
    parser.add_argument("--cache_dir", default="./cache")

    # Model (must match training config)
    parser.add_argument("--in_channels",    default=4,   type=int)
    parser.add_argument("--out_channels",   default=3,   type=int)
    parser.add_argument("--feature_size",   default=48,  type=int)
    parser.add_argument("--roi_size",       default=128, type=int)
    parser.add_argument("--sw_batch_size",  default=4,   type=int)
    parser.add_argument("--infer_overlap",  default=0.5, type=float)
    parser.add_argument("--use_checkpoint", default=True)
    parser.add_argument("--amp",            default=True)

    parser.add_argument("--compute_hd95",   action="store_true",
                        help="Also compute Hausdorff Distance 95 (slower)")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Load model from checkpoint
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str, args) -> torch.nn.Module:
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

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Evaluate one model on the validation loader
# ---------------------------------------------------------------------------

def evaluate_model(model, loader, args, compute_hd95: bool = False):
    """
    Returns:
        results : dict with keys 'WT', 'TC', 'ET', 'mean'
                  each containing a list of per-sample values.
        hd_results (optional): same structure for HD95.
    """
    post_sigmoid = Activations(sigmoid=True)
    post_pred    = AsDiscrete(threshold=0.5)

    model_inferer = partial(
        sliding_window_inference,
        roi_size      = (args.roi_size,) * 3,
        sw_batch_size = args.sw_batch_size,
        predictor     = model,
        overlap       = args.infer_overlap,
    )

    dice_metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.NONE,   # per-sample
        get_not_nans=True,
    )
    if compute_hd95:
        hd_metric = HausdorffDistanceMetric(
            include_background=True,
            percentile=95,
            reduction=MetricReduction.NONE,
            get_not_nans=True,
        )

    all_dice = []
    all_hd   = []

    with torch.no_grad():
        for batch in loader:
            image  = batch["image"].cuda(non_blocking=True)
            target = batch["label"].cuda(non_blocking=True)

            with autocast(enabled=args.amp):
                logits = model_inferer(image)

            preds   = [post_pred(post_sigmoid(o)) for o in logits]
            targets = list(target)

            dice_metric(y_pred=preds, y=targets)
            d, _ = dice_metric.aggregate()       # [B, 3] or [1, 3]
            all_dice.append(d.cpu().numpy())
            dice_metric.reset()

            if compute_hd95:
                hd_metric(y_pred=preds, y=targets)
                h, _ = hd_metric.aggregate()
                all_hd.append(h.cpu().numpy())
                hd_metric.reset()

    all_dice = np.concatenate(all_dice, axis=0)   # [N, 3]

    results = {
        "WT":   all_dice[:, 0].tolist(),
        "TC":   all_dice[:, 1].tolist(),
        "ET":   all_dice[:, 2].tolist(),
    }
    results["mean"] = np.mean(all_dice, axis=1).tolist()

    if compute_hd95 and len(all_hd) > 0:
        all_hd = np.concatenate(all_hd, axis=0)
        hd_results = {
            "WT":   all_hd[:, 0].tolist(),
            "TC":   all_hd[:, 1].tolist(),
            "ET":   all_hd[:, 2].tolist(),
        }
        hd_results["mean"] = np.mean(all_hd, axis=1).tolist()
        return results, hd_results

    return results, None


# ---------------------------------------------------------------------------
# Print comparison table
# ---------------------------------------------------------------------------

def print_table(baseline_res, finetune_res,
                baseline_hd=None, finetune_hd=None):
    """Print a formatted side-by-side Dice (and HD95) comparison."""
    metrics = ["WT", "TC", "ET", "mean"]
    header  = f"{'Metric':<10} {'Baseline':>12} {'VoCo FT':>12} {'Δ (FT-Base)':>14}"
    sep     = "-" * len(header)

    print("\n" + "=" * len(header))
    print("DICE SCORE COMPARISON (mean ± std)")
    print("=" * len(header))
    print(header)
    print(sep)

    for m in metrics:
        b_arr = np.array(baseline_res[m])
        f_arr = np.array(finetune_res[m])
        b_str = f"{b_arr.mean():.4f} ± {b_arr.std():.4f}"
        f_str = f"{f_arr.mean():.4f} ± {f_arr.std():.4f}"
        delta = f_arr.mean() - b_arr.mean()
        sign  = "+" if delta >= 0 else ""
        print(f"{m:<10} {b_str:>12} {f_str:>12} {sign}{delta:+.4f}")

    if baseline_hd is not None and finetune_hd is not None:
        print()
        print("=" * len(header))
        print("HAUSDORFF DISTANCE 95 COMPARISON (mean ± std)")
        print("=" * len(header))
        print(header)
        print(sep)
        for m in metrics:
            b_arr = np.array(baseline_hd[m])
            f_arr = np.array(finetune_hd[m])
            b_str = f"{b_arr.mean():.2f} ± {b_arr.std():.2f}"
            f_str = f"{f_arr.mean():.2f} ± {f_arr.std():.2f}"
            delta = f_arr.mean() - b_arr.mean()
            sign  = "+" if delta >= 0 else ""
            # For HD95 lower is better, so negative delta is better
            print(f"{m:<10} {b_str:>12} {f_str:>12} {sign}{delta:+.2f}")

    print(sep)
    print()


# ---------------------------------------------------------------------------
# Save figure
# ---------------------------------------------------------------------------

def save_comparison_figure(baseline_res, finetune_res, output_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        metrics = ["WT", "TC", "ET", "mean"]
        b_means = [np.mean(baseline_res[m]) for m in metrics]
        f_means = [np.mean(finetune_res[m]) for m in metrics]

        x   = np.arange(len(metrics))
        w   = 0.35
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - w / 2, b_means, w, label="Baseline (random init)", color="#4C8EE1")
        ax.bar(x + w / 2, f_means, w, label="VoCo Fine-tuned",        color="#E8704A")

        ax.set_ylabel("Dice Score")
        ax.set_title("BraTS2020 Segmentation: Baseline vs VoCo Fine-tuned")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        # Annotate bars
        for i, (b, f) in enumerate(zip(b_means, f_means)):
            ax.text(i - w / 2, b + 0.01, f"{b:.3f}", ha="center", va="bottom",
                    fontsize=8)
            ax.text(i + w / 2, f + 0.01, f"{f:.3f}", ha="center", va="bottom",
                    fontsize=8)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        return True
    except Exception as exc:
        print(f"[WARN] Could not save figure: {exc}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    logger = get_logger("evaluate")
    os.makedirs(args.output_dir, exist_ok=True)

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

    # ---- Data ----
    # Use the same val split as during training (same seed & val_ratio)
    # We pass batch_size=1 implicitly through get_finetune_loaders
    class _FakeArgs:
        pass
    fa = _FakeArgs()
    fa.data_dir    = args.data_dir
    fa.val_ratio   = args.val_ratio
    fa.num_workers = args.num_workers
    fa.batch_size  = 1
    fa.roi_size    = args.roi_size
    fa.cache_mode  = args.cache_mode
    fa.cache_rate  = args.cache_rate
    fa.cache_dir   = args.cache_dir

    _, val_loader = get_finetune_loaders(fa)

    # ---- Load models ----
    logger.info("Loading baseline model …")
    baseline_model = load_model(args.baseline_ckpt, args)

    logger.info("Loading VoCo fine-tuned model …")
    finetune_model = load_model(args.finetune_ckpt, args)

    # ---- Evaluate ----
    logger.info("Evaluating baseline …")
    t0 = time.time()
    base_dice, base_hd = evaluate_model(
        baseline_model, val_loader, args, args.compute_hd95
    )
    logger.info(f"  Done in {time.time()-t0:.1f}s")

    logger.info("Evaluating VoCo fine-tuned …")
    t0 = time.time()
    ft_dice, ft_hd = evaluate_model(
        finetune_model, val_loader, args, args.compute_hd95
    )
    logger.info(f"  Done in {time.time()-t0:.1f}s")

    # ---- Report ----
    print_table(base_dice, ft_dice, base_hd, ft_hd)

    # ---- Save CSV ----
    rows = []
    for m in ["WT", "TC", "ET", "mean"]:
        rows.append({
            "metric":         m,
            "baseline_mean":  np.mean(base_dice[m]),
            "baseline_std":   np.std(base_dice[m]),
            "voco_ft_mean":   np.mean(ft_dice[m]),
            "voco_ft_std":    np.std(ft_dice[m]),
            "delta":          np.mean(ft_dice[m]) - np.mean(base_dice[m]),
        })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output_dir, "comparison_dice.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    logger.info(f"CSV saved → {csv_path}")

    # ---- Save figure ----
    fig_path = os.path.join(args.output_dir, "comparison_dice.png")
    if save_comparison_figure(base_dice, ft_dice, fig_path):
        logger.info(f"Figure saved → {fig_path}")

    # Summary
    b_mean = np.mean(base_dice["mean"])
    f_mean = np.mean(ft_dice["mean"])
    delta  = f_mean - b_mean
    sign   = "↑" if delta >= 0 else "↓"
    logger.info(
        f"\nSummary:\n"
        f"  Baseline mean Dice : {b_mean:.4f}\n"
        f"  VoCo FT  mean Dice : {f_mean:.4f}\n"
        f"  Improvement        : {sign} {abs(delta):.4f}"
    )


if __name__ == "__main__":
    main()
