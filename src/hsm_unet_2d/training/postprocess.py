from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage
from torch import Tensor

from .spider_postprocess import postprocess_spider_volume

SINGLE_STRUCTURE_CLASSES = (1, 2, 5)


def postprocess_mask(dataset: str, mask: Tensor, *, enabled: bool, ours_lcc: bool) -> Tensor:
    if not enabled:
        return mask
    if dataset == "spider":
        return postprocess_spider_volume(mask)
    if not ours_lcc:
        return mask
    original = mask.detach().cpu().numpy()
    cleaned = original.copy()
    for class_id in SINGLE_STRUCTURE_CLASSES:
        labels, count = ndimage.label(original == class_id)
        if count > 1:
            sizes = np.bincount(labels.ravel())[1:]
            largest = int(np.argmax(sizes)) + 1
            cleaned[(labels > 0) & (labels != largest)] = 0
    return torch.from_numpy(cleaned).to(device=mask.device, dtype=mask.dtype)
