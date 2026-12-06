from __future__ import annotations

import numpy as np
import torch


def regions_from_label_groups(seg, label_groups):
    if isinstance(seg, np.ndarray):
        regions = [np.isin(seg, tuple(labels)).astype(np.float32) for labels in label_groups]
        return np.stack(regions, axis=0)

    regions = []
    for labels in label_groups:
        mask = torch.zeros_like(seg, dtype=torch.bool)
        for label in labels:
            mask |= seg == int(label)
        regions.append(mask.float())
    return torch.stack(regions, dim=0)


def label_from_regions(*regions, labels=None):
    if not regions:
        raise ValueError("At least one region is required")
    if labels is None:
        labels = list(range(1, len(regions) + 1))

    first = regions[0]
    if isinstance(first, np.ndarray):
        out = np.zeros_like(first, dtype=np.int32)
        for region, label in zip(regions, labels):
            out[region > 0.5] = int(label)
        return out

    out = torch.zeros_like(first, dtype=torch.int32)
    for region, label in zip(regions, labels):
        out[region > 0.5] = int(label)
    return out
