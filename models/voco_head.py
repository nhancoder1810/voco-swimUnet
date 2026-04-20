"""
VoCo Head – adapted from the original VoCo (CVPR 2024) for 4-channel MRI input.

Architecture:
    - Backbone : SwinTransformer (same as SwinUNETR encoder) with in_chans=4
    - Student  : receives gradients
    - Teacher  : EMA copy of student (no gradients)
    - Projection head: 3-layer MLP  (same as original VoCo)

Loss components returned by forward():
    pos_loss  – positive contrastive loss (crops that overlap with a base region)
    neg_loss  – negative regularisation (crops that do NOT overlap)
    base_loss – regularisation to keep base-crop representations distinct

Reference:
    Wu et al. "VoCo: A Simple-yet-Effective Volume Contrastive Learning
    Framework for 3D Medical Image Analysis." CVPR 2024.
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from monai.networks.nets.swin_unetr import SwinTransformer as SwinViT
from monai.utils import ensure_tuple_rep


# ---------------------------------------------------------------------------
# Projection head (3-layer MLP with BN + ReLU)
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 1488, hidden_dim: int = 2048,
                 out_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Swin encoder + multi-scale pooling
# ---------------------------------------------------------------------------

class SwinVoCoEncoder(nn.Module):
    """
    SwinViT backbone that returns a single feature vector per input patch.

    Multi-scale pooling is used so that the representation captures context
    from all encoder stages (same spirit as the original VoCo encoder head).

    For SwinUNETR with feature_size=48 the stage output channels are:
        stage-0 : 48,  stage-1 : 96,  stage-2 : 192,
        stage-3 : 384, stage-4 : 768   → total cat = 1 488
    """

    def __init__(self, in_channels: int = 4, feature_size: int = 48,
                 dropout_path_rate: float = 0.0, use_checkpoint: bool = True):
        super().__init__()

        self.swinViT = SwinViT(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=ensure_tuple_rep(7, 3),
            patch_size=ensure_tuple_rep(2, 3),
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=dropout_path_rate,
            norm_layer=nn.LayerNorm,
            use_checkpoint=use_checkpoint,
        )

        # feature_size * (1 + 2 + 4 + 8 + 16) = feature_size * 31
        # But MONAI SwinViT returns 5 tensors with dims:
        # [fs, 2fs, 4fs, 8fs, 16fs]
        multi_scale_dim = feature_size * (1 + 2 + 4 + 8 + 16)  # = 31 * 48 = 1488
        self.proj_head  = ProjectionHead(multi_scale_dim, 2048, 2048)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W, D]
        Returns:
            feat: [B, 2048]  – projected feature vector
        """
        hidden = self.swinViT(x)   # list of 5 tensors [B, C_i, H_i, W_i, D_i]

        b = x.size(0)
        pooled = []
        for h in hidden:
            p = F.adaptive_avg_pool3d(h, (1, 1, 1)).view(b, -1)
            pooled.append(p)

        feat = torch.cat(pooled, dim=1)   # [B, multi_scale_dim]
        return self.proj_head(feat)        # [B, 2048]


# ---------------------------------------------------------------------------
# VoCo loss helpers
# ---------------------------------------------------------------------------

def online_assign(feats: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine-similarity logits between query crops and base crops.

    Args:
        feats : [N, D]  – projected random (query) crops
        bases : [K, D]  – projected base (key) crops
    Returns:
        logits: [N, K]  – ReLU-clipped cosine similarities
    """
    # Normalise
    feats_n = F.normalize(feats, dim=1)   # [N, D]
    bases_n = F.normalize(bases, dim=1)   # [K, D]
    sims    = torch.mm(feats_n, bases_n.t())   # [N, K]
    return F.relu(sims)


def voco_ce_loss(labels: torch.Tensor,
                 logits: torch.Tensor):
    """
    VoCo contrastive loss (positive + negative).

    Args:
        labels : [N, K]  – soft assignment ground truth
        logits : [N, K]  – predicted similarities
    Returns:
        pos_loss, neg_loss  – scalar tensors
    """
    pos_dis  = torch.abs(labels - logits)
    pos_loss = (-labels * torch.log(1.0 - pos_dis + 1e-6)).sum() \
               / (labels.sum() + 1e-6)

    neg_lab  = (labels == 0).float()
    neg_loss = (neg_lab * logits ** 2).sum() / (neg_lab.sum() + 1e-6)

    return pos_loss, neg_loss


def regularization_loss(bases: torch.Tensor) -> torch.Tensor:
    """
    Encourage base-crop representations to be mutually dissimilar.

    Args:
        bases : [K, D]
    Returns:
        scalar loss
    """
    k = bases.size(0)
    loss = torch.tensor(0.0, device=bases.device)
    num  = 0
    bases_d = bases.detach()          # no gradient through regularisation targets
    for i in range(k):
        for j in range(k):
            if i != j:
                simi = F.cosine_similarity(
                    bases_d[i].unsqueeze(0), bases_d[j].unsqueeze(0), dim=1
                )
                loss = loss + F.relu(simi) ** 2
                num  += 1
    return loss / max(num, 1)


# ---------------------------------------------------------------------------
# Full VoCo model (student + teacher EMA)
# ---------------------------------------------------------------------------

class VoCoHead(nn.Module):
    """
    Full VoCo model with student-teacher EMA for 4-channel MRI input.

    forward(random_crops, labels, base_crops) → (pos_loss, neg_loss, base_loss)

    Tensor shapes per *patient* (single item in a batch):
        random_crops  : [sw_batch_size, C, roi, roi, roi]
        labels        : [sw_batch_size, n_base_crops]
        base_crops    : [n_base_crops,  C, roi, roi, roi]

    The DataLoader produces batches of B patients; the first dimension of
    each tensor is therefore B * sw_batch_size (or B * n_base_crops).
    The forward method receives the **already-collated** batch where:
        random_crops  : [B, sw_batch_size, C, roi, roi, roi]
        labels        : [B, sw_batch_size, n_base_crops]
        base_crops    : [B, n_base_crops,  C, roi, roi, roi]
    """

    def __init__(self, in_channels: int = 4, feature_size: int = 48,
                 dropout_path_rate: float = 0.0, use_checkpoint: bool = True,
                 ema_momentum: float = 0.99):
        super().__init__()

        self.ema_momentum = ema_momentum

        self.student = SwinVoCoEncoder(
            in_channels=in_channels,
            feature_size=feature_size,
            dropout_path_rate=dropout_path_rate,
            use_checkpoint=use_checkpoint,
        )

        self.teacher = copy.deepcopy(self.student)
        # Teacher never updated by optimiser
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _ema_update(self):
        """Exponential Moving Average update of teacher from student."""
        m = self.ema_momentum
        for ps, pt in zip(self.student.parameters(),
                          self.teacher.parameters()):
            pt.data = m * pt.data + (1.0 - m) * ps.data

    # ------------------------------------------------------------------
    def forward(self, random_crops: torch.Tensor,
                labels: torch.Tensor,
                base_crops: torch.Tensor):
        """
        Args:
            random_crops  : [B, SW, C, roi, roi, roi]
            labels        : [B, SW, K]
            base_crops    : [B, K,  C, roi, roi, roi]
        Returns:
            pos_loss, neg_loss, base_loss  (scalars)
        """
        B, SW, C, *roi_shape = random_crops.shape
        _, K, *_ = base_crops.shape

        # Flatten batch×crops for joint forward pass
        rc_flat   = random_crops.view(B * SW, C, *roi_shape)
        bc_flat   = base_crops.view(B * K,  C, *roi_shape)
        all_input = torch.cat([rc_flat, bc_flat], dim=0)

        # Student forward
        stu_all = self.student(all_input)            # [(B*SW + B*K), 2048]
        stu_rc  = stu_all[:B * SW]                   # [B*SW, 2048]
        stu_bc  = stu_all[B * SW:]                   # [B*K,  2048]

        # Teacher forward (no grad)
        self._ema_update()
        with torch.no_grad():
            tea_all = self.teacher(all_input).detach()
            tea_rc  = tea_all[:B * SW]
            tea_bc  = tea_all[B * SW:]

        # Per-patient loss accumulation
        total_pos  = torch.tensor(0.0, device=rc_flat.device)
        total_neg  = torch.tensor(0.0, device=rc_flat.device)
        total_base = torch.tensor(0.0, device=rc_flat.device)

        for i in range(B):
            stu_crops_i  = stu_rc[i * SW:(i + 1) * SW]   # [SW, D]
            tea_crops_i  = tea_rc[i * SW:(i + 1) * SW]
            stu_bases_i  = stu_bc[i * K: (i + 1) * K]    # [K,  D]
            tea_bases_i  = tea_bc[i * K: (i + 1) * K]
            lbl_i        = labels[i]                       # [SW, K]

            # Symmetric cross prediction (student crops vs teacher bases, vice versa)
            logits_st = online_assign(stu_crops_i, tea_bases_i)  # [SW, K]
            logits_ts = online_assign(tea_crops_i, stu_bases_i)  # [SW, K]
            logits    = (logits_st + logits_ts) * 0.5

            pos, neg   = voco_ce_loss(lbl_i, logits)
            base_loss  = regularization_loss(stu_bases_i)

            total_pos  = total_pos  + pos
            total_neg  = total_neg  + neg
            total_base = total_base + base_loss

        return total_pos / B, total_neg / B, total_base / B


# ---------------------------------------------------------------------------
# Helper: extract only the SwinViT backbone weights for fine-tuning
# ---------------------------------------------------------------------------

def extract_backbone_weights(voco_state_dict: dict) -> dict:
    """
    Extract the SwinViT backbone weights from a VoCoHead checkpoint so they
    can be loaded into a SwinUNETR model (strict=False).

    The VoCoHead saves weights under 'student.swinViT.*'.
    SwinUNETR expects 'swinViT.*'.
    """
    out = {}
    prefix = "student.swinViT."
    for k, v in voco_state_dict.items():
        if k.startswith(prefix):
            new_key = "swinViT." + k[len(prefix):]
            out[new_key] = v
    return out
