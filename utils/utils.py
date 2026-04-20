"""Utility functions shared across training scripts."""

import os
import logging
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Running average meter
# ---------------------------------------------------------------------------

class AverageMeter:
    """Tracks a running mean of a scalar (e.g., loss, accuracy)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0.0

    def update(self, val, n: float = 1.0):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count if self.count > 0 else 0.0


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_registered_loggers = set()


def get_logger(name: str, level=logging.INFO) -> logging.Logger:
    """Return (and lazily configure) a named logger with a StreamHandler."""
    if name in _registered_loggers:
        return logging.getLogger(name)
    _registered_loggers.add(name)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    ch = logging.StreamHandler()
    ch.setLevel(level)
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer=None, scheduler=None):
    """Load a checkpoint and return (start_epoch, best_acc)."""
    ckpt = torch.load(path, map_location="cpu")

    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)

    start_epoch = ckpt.get("epoch", 0)
    best_acc    = ckpt.get("best_acc", 0.0)

    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    if scheduler is not None and "scheduler" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception:
            pass

    return start_epoch, best_acc


# ---------------------------------------------------------------------------
# BraTS metric helpers
# ---------------------------------------------------------------------------

def dice_score(pred: np.ndarray, target: np.ndarray,
               smooth: float = 1e-6) -> float:
    """Compute binary Dice score between two boolean/0-1 arrays."""
    inter = (pred * target).sum()
    return (2.0 * inter + smooth) / (pred.sum() + target.sum() + smooth)


def compute_brats_dice(pred_logits: torch.Tensor,
                       target: torch.Tensor,
                       threshold: float = 0.5):
    """
    Compute Dice scores for WT, TC, ET from model predictions.

    Args:
        pred_logits : [B, 3, H, W, D]  – raw logits (before sigmoid)
        target      : [B, 3, H, W, D]  – multi-channel binary labels
        threshold   : sigmoid threshold for binarisation
    Returns:
        dict with keys 'WT', 'TC', 'ET', 'mean'
    """
    pred  = (torch.sigmoid(pred_logits).detach().cpu().numpy() > threshold)
    tgt   = target.detach().cpu().numpy().astype(bool)

    names  = ["WT", "TC", "ET"]
    scores = {}
    for i, name in enumerate(names):
        dices = [
            dice_score(pred[b, i], tgt[b, i])
            for b in range(pred.shape[0])
        ]
        scores[name] = float(np.mean(dices))
    scores["mean"] = float(np.mean(list(scores.values())))
    return scores


# ---------------------------------------------------------------------------
# GPU / environment
# ---------------------------------------------------------------------------

def set_deterministic(seed: int = 42):
    """Seed everything for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
