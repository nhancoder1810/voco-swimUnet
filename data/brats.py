"""
BraTS2020 Dataset Utilities for VoCo Pre-training and Segmentation Fine-tuning.

BraTS2020 structure expected:
    data_dir/
        BraTS20_Training_001/
            BraTS20_Training_001_flair.nii.gz
            BraTS20_Training_001_t1.nii.gz
            BraTS20_Training_001_t1ce.nii.gz
            BraTS20_Training_001_t2.nii.gz
            BraTS20_Training_001_seg.nii.gz
        ...

Label mapping:
    0  -> background
    1  -> necrotic tumor core (NCR/NET)
    2  -> peritumoral edema (ED)
    4  -> GD-enhancing tumor (ET)

Multi-channel segmentation targets:
    Channel 0 (WT): Whole Tumor = labels {1, 2, 4}
    Channel 1 (TC): Tumor Core  = labels {1, 4}
    Channel 2 (ET): Enhancing Tumor = labels {4}
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from monai.data import CacheDataset, PersistentDataset, Dataset as MonaiDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
    ConvertToMultiChannelBasedOnBratsClassesd, Orientationd, Spacingd,
    RandSpatialCropd, RandFlipd, RandRotate90d, NormalizeIntensityd,
    RandScaleIntensityd, RandShiftIntensityd, CropForegroundd, SpatialPadd,
)


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def get_brats_datalist(data_dir: str, mode: str = "train",
                        val_ratio: float = 0.2, seed: int = 42):
    """
    Scan *data_dir* for BraTS2020 patient folders and return a list of dicts.

    Each dict has:
        image : list[str]  – [flair, t1ce, t2, t1] paths (channel order)
        label : str | None – segmentation path, or None for unlabelled data
        name  : str        – patient folder name

    Args:
        data_dir  : root directory containing one sub-folder per patient.
        mode      : "train" | "val" | "all"
        val_ratio : fraction of patients held out for validation.
        seed      : random seed for reproducible split.
    """
    patients = []
    patient_folders = sorted([
        f for f in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, f))
    ])

    for name in patient_folders:
        p = os.path.join(data_dir, name)
        flair = os.path.join(p, f"{name}_flair.nii.gz")
        t1    = os.path.join(p, f"{name}_t1.nii.gz")
        t1ce  = os.path.join(p, f"{name}_t1ce.nii.gz")
        t2    = os.path.join(p, f"{name}_t2.nii.gz")
        seg   = os.path.join(p, f"{name}_seg.nii.gz")

        if not all(os.path.exists(f) for f in [flair, t1, t1ce, t2]):
            continue

        patients.append({
            "image": [flair, t1ce, t2, t1],   # FLAIR, T1CE, T2, T1
            "label": seg if os.path.exists(seg) else None,
            "name" : name,
        })

    # Reproducible shuffle then split
    rng = random.Random(seed)
    rng.shuffle(patients)

    if mode == "all":
        return patients

    n_val = max(1, int(len(patients) * val_ratio))
    if mode == "val":
        return patients[:n_val]
    return patients[n_val:]   # "train"


# ---------------------------------------------------------------------------
# Label helper
# ---------------------------------------------------------------------------

def convert_brats_labels(seg: np.ndarray) -> np.ndarray:
    """
    Convert a BraTS segmentation map to a 3-channel binary tensor.

    Input  : [H, W, D]   int array with values in {0, 1, 2, 4}
    Output : [3, H, W, D] float32 array  (WT, TC, ET)
    """
    out = np.zeros((3,) + seg.shape, dtype=np.float32)
    out[0] = ((seg == 1) | (seg == 2) | (seg == 4)).astype(np.float32)  # WT
    out[1] = ((seg == 1) | (seg == 4)).astype(np.float32)                # TC
    out[2] = (seg == 4).astype(np.float32)                               # ET
    return out


def zscore_normalize(volume: np.ndarray) -> np.ndarray:
    """
    Z-score normalise each channel of *volume* using only non-zero voxels.

    Input / Output: [C, H, W, D] float32
    """
    out = volume.copy()
    for c in range(out.shape[0]):
        mask = out[c] > 0
        if mask.sum() > 0:
            mu  = out[c][mask].mean()
            std = out[c][mask].std()
            out[c] = np.where(mask, (out[c] - mu) / (std + 1e-8), 0.0)
    return out


# ---------------------------------------------------------------------------
# VoCo Pre-training Dataset
# ---------------------------------------------------------------------------

class VoCoPretrainDataset(Dataset):
    """
    Dataset for VoCo self-supervised pre-training.

    For each patient volume the __getitem__ returns:
        random_crops  : Tensor [sw_batch_size, C, roi, roi, roi]  – query crops
        position_labels: Tensor [sw_batch_size, n_base_crops]     – soft assignment
        base_crops    : Tensor [n_base_crops,  C, roi, roi, roi]  – key crops
    """

    def __init__(self, dataset, roi_size: int = 64,
                 n_base_crops: int = 8, sw_batch_size: int = 4):
        self.dataset      = dataset
        self.roi_size     = roi_size
        self.sw_batch_size = sw_batch_size
        self.n_base_crops = n_base_crops

        # We arrange base crops on a cube grid, e.g. 2×2×2 = 8
        g = round(n_base_crops ** (1 / 3))
        assert g ** 3 == n_base_crops, \
            f"n_base_crops must be a perfect cube (e.g. 8). Got {n_base_crops}."
        self.grid = g

    # ------------------------------------------------------------------
    def _base_positions(self, shape):
        """Return list of (x, y, z) centres for n_base_crops on a cube grid."""
        H, W, D = shape
        R = self.roi_size // 2
        positions = []
        for i in range(self.grid):
            for j in range(self.grid):
                for k in range(self.grid):
                    x = int((i + 0.5) * H / self.grid)
                    y = int((j + 0.5) * W / self.grid)
                    z = int((k + 0.5) * D / self.grid)
                    x = int(np.clip(x, R, H - R))
                    y = int(np.clip(y, R, W - R))
                    z = int(np.clip(z, R, D - R))
                    positions.append((x, y, z))
        return positions

    def _extract_crop(self, vol, center, size):
        """Extract and pad (if needed) a [C, size, size, size] crop."""
        H, W, D = vol.shape[1:]
        R = size // 2
        cx, cy, cz = center
        x1, x2 = max(0, cx - R), min(H, cx + R)
        y1, y2 = max(0, cy - R), min(W, cy + R)
        z1, z2 = max(0, cz - R), min(D, cz + R)
        crop = vol[:, x1:x2, y1:y2, z1:z2]

        # Pad to (C, size, size, size) if volume boundary was reached
        ph = size - crop.shape[1]
        pw = size - crop.shape[2]
        pd = size - crop.shape[3]
        if ph > 0 or pw > 0 or pd > 0:
            crop = np.pad(crop,
                          ((0, 0), (0, ph), (0, pw), (0, pd)),
                          mode="constant")
        return crop

    def _soft_label(self, center, base_positions):
        """
        Compute overlap-based soft assignment of a crop to each base region.
        Returns float32 array of shape [n_base_crops].
        """
        R = self.roi_size // 2
        cx, cy, cz = center
        cx1, cx2 = cx - R, cx + R
        cy1, cy2 = cy - R, cy + R
        cz1, cz2 = cz - R, cz + R

        labels = np.zeros(len(base_positions), dtype=np.float32)
        for idx, (bx, by, bz) in enumerate(base_positions):
            ox = max(0, min(cx2, bx + R) - max(cx1, bx - R))
            oy = max(0, min(cy2, by + R) - max(cy1, by - R))
            oz = max(0, min(cz2, bz + R) - max(cz1, bz - R))
            labels[idx] = (ox * oy * oz) / (self.roi_size ** 3)
        return labels

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        vol = item["image"]
        if isinstance(vol, torch.Tensor):
            vol = vol.detach().cpu().numpy()
        else:
            vol = np.asarray(vol)
        vol = vol.astype(np.float32, copy=False)

        # Random flips as augmentation
        for ax in range(1, 4):
            if np.random.rand() > 0.5:
                vol = np.flip(vol, axis=ax).copy()

        H, W, D = vol.shape[1:]
        R = self.roi_size // 2

        base_pos = self._base_positions((H, W, D))

        # ---------- base crops ----------
        base_crops = np.stack(
            [self._extract_crop(vol, p, self.roi_size) for p in base_pos],
            axis=0
        )  # [n_base_crops, 4, roi, roi, roi]

        # ---------- random query crops ----------
        random_crops, position_labels = [], []
        for _ in range(self.sw_batch_size):
            rx = np.random.randint(R, H - R)
            ry = np.random.randint(R, W - R)
            rz = np.random.randint(R, D - R)
            random_crops.append(self._extract_crop(vol, (rx, ry, rz), self.roi_size))
            position_labels.append(self._soft_label((rx, ry, rz), base_pos))

        random_crops    = np.stack(random_crops,    axis=0)   # [sw, 4, roi, roi, roi]
        position_labels = np.stack(position_labels, axis=0)   # [sw, n_base]

        return (
            torch.from_numpy(random_crops).float(),      # query crops
            torch.from_numpy(position_labels).float(),   # position labels
            torch.from_numpy(base_crops).float(),        # base crops (keys)
        )


# ---------------------------------------------------------------------------
# Segmentation Fine-tuning / Baseline Dataset  (uses MONAI transforms)
# ---------------------------------------------------------------------------

class BraTSSegDataset(Dataset):
    """
    BraTS2020 dataset for supervised segmentation (fine-tuning & baseline).

    Returns {'image': Tensor [4, H, W, D], 'label': Tensor [3, H, W, D]}.
    """

    def __init__(self, data_list, transform=None):
        # Keep only entries that have a valid label
        self.data_list = [d for d in data_list if d["label"] is not None]
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = dict(self.data_list[idx])   # shallow copy
        if self.transform is not None:
            data = self.transform(data)
        return data


def get_seg_transforms(roi_size: int = 128, train: bool = True):
    """
    Return MONAI Compose transforms for BraTS segmentation.
    The 'image' key is a list of 4 .nii.gz paths → [4, H, W, D].
    """
    shared = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="label"),
        EnsureTyped(keys=["image", "label"]),
        ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]

    if train:
        aug = [
            RandSpatialCropd(
                keys=["image", "label"],
                roi_size=[roi_size] * 3,
                random_size=False,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=["image", "label"], prob=0.2, max_k=3),
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            EnsureTyped(keys=["image", "label"]),
        ]
    else:
        # Validation: pad to at least roi_size on each axis
        aug = [
            SpatialPadd(keys=["image", "label"],
                        spatial_size=[roi_size] * 3),
            EnsureTyped(keys=["image", "label"]),
        ]

    return Compose(shared + aug)


def get_pretrain_transforms():
    """Deterministic MONAI transforms for cached VoCo pre-training volumes."""
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureTyped(keys=["image"], track_meta=False),
        Orientationd(keys=["image"], axcodes="RAS"),
        CropForegroundd(keys=["image"], source_key="image"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])


def _build_monai_dataset(data, transform, args, stage: str):
    cache_mode = getattr(args, "cache_mode", "none")
    cache_rate = getattr(args, "cache_rate", 1.0)
    cache_dir = getattr(args, "cache_dir", "./cache")

    if cache_mode == "cache":
        return CacheDataset(
            data=data,
            transform=transform,
            cache_rate=cache_rate,
            num_workers=getattr(args, "num_workers", 0),
            copy_cache=False,
        )

    if cache_mode == "persistent":
        return PersistentDataset(
            data=data,
            transform=transform,
            cache_dir=os.path.join(cache_dir, stage),
        )

    return MonaiDataset(data=data, transform=transform)


# ---------------------------------------------------------------------------
# DataLoader factories
# ---------------------------------------------------------------------------

def get_pretrain_loader(args):
    """DataLoader for VoCo pre-training (uses all available patients)."""
    data_list = get_brats_datalist(args.data_dir, mode="all")
    print(f"[Pretrain] Total patients: {len(data_list)}")

    base_dataset = _build_monai_dataset(
        data=data_list,
        transform=get_pretrain_transforms(),
        args=args,
        stage="pretrain",
    )

    dataset = VoCoPretrainDataset(
        dataset=base_dataset,
        roi_size=args.roi_size,
        n_base_crops=args.n_base_crops,
        sw_batch_size=args.sw_batch_size,
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )


def get_finetune_loaders(args):
    """Train + Val DataLoaders for supervised segmentation."""
    train_list = get_brats_datalist(args.data_dir, mode="train",
                                     val_ratio=args.val_ratio)
    val_list   = get_brats_datalist(args.data_dir, mode="val",
                                     val_ratio=args.val_ratio)
    print(f"[Seg] Train: {len(train_list)}  Val: {len(val_list)}")

    train_ds = _build_monai_dataset(
        data=[d for d in train_list if d["label"] is not None],
        transform=get_seg_transforms(args.roi_size, train=True),
        args=args,
        stage="train",
    )
    val_ds = _build_monai_dataset(
        data=[d for d in val_list if d["label"] is not None],
        transform=get_seg_transforms(args.roi_size, train=False),
        args=args,
        stage="val",
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=1,
                              shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader
