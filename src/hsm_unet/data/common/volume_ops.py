from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as distance


def normalize_image(img: np.ndarray) -> np.ndarray:
    lower, upper = np.percentile(img, (1, 99))
    img = np.clip(img, lower, upper)
    mean = float(img.mean())
    std = float(img.std())
    if std < 1e-6:
        std = 1.0
    img = (img - mean) / std
    return np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def resize_image_mask(
    image: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor,
    target_size: tuple[int, int, int] | None,
) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
    if target_size is None:
        return image, mask

    image_is_np = isinstance(image, np.ndarray)
    mask_is_np = isinstance(mask, np.ndarray)

    image_t = torch.from_numpy(image).float() if image_is_np else image.float()
    mask_t = torch.from_numpy(mask).float() if mask_is_np else mask.float()

    image_t = F.interpolate(
        image_t.unsqueeze(0),
        size=target_size,
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)
    mask_t = F.interpolate(
        mask_t.unsqueeze(0).unsqueeze(0),
        size=target_size,
        mode="nearest",
    ).squeeze(0).squeeze(0).long()

    if image_is_np:
        return image_t.numpy().astype(np.float32, copy=False), mask_t.numpy().astype(np.uint8, copy=False)
    return image_t, mask_t


def mask_to_regions(mask: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if isinstance(mask, np.ndarray):
        wt = ((mask == 1) | (mask == 2) | (mask == 3)).astype(np.float32)
        tc = ((mask == 1) | (mask == 3)).astype(np.float32)
        et = (mask == 3).astype(np.float32)
        return np.stack([wt, tc, et], axis=0)
    wt = ((mask == 1) | (mask == 2) | (mask == 3)).float()
    tc = ((mask == 1) | (mask == 3)).float()
    et = (mask == 3).float()
    return torch.stack([wt, tc, et], dim=0)


def compute_edts(segmentation: np.ndarray) -> np.ndarray:
    posmask = segmentation.astype(bool)
    if not posmask.any():
        return np.zeros_like(segmentation, dtype=np.float32)
    negmask = ~posmask
    res = distance(negmask) * negmask - (distance(posmask) - 1) * posmask
    return res.astype(np.float32)


def compute_dist_map(mask: np.ndarray) -> np.ndarray:
    mask3 = mask_to_regions(mask)
    return np.stack([compute_edts(mask3[c]) for c in range(mask3.shape[0])], axis=0).astype(np.float32)
