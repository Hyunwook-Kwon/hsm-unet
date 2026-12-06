from __future__ import annotations

import numpy as np
import torch

from hsm_unet.data.profile import DatasetProfile
from hsm_unet.data import registry


def _seg_to_regions(seg):
    if isinstance(seg, np.ndarray):
        wt = ((seg == 1) | (seg == 2) | (seg == 3)).astype(np.float32)
        tc = ((seg == 1) | (seg == 3)).astype(np.float32)
        et = (seg == 3).astype(np.float32)
        return np.stack([wt, tc, et], axis=0)
    wt = ((seg == 1) | (seg == 2) | (seg == 3)).float()
    tc = ((seg == 1) | (seg == 3)).float()
    et = (seg == 3).float()
    return torch.stack([wt, tc, et], dim=0)


def _regions_to_label(wt, tc, et):
    if isinstance(wt, np.ndarray):
        label = np.zeros_like(wt, dtype=np.int32)
        label[wt > 0.5] = 2
        label[tc > 0.5] = 1
        label[et > 0.5] = 3
        return label
    label = torch.zeros_like(wt, dtype=torch.int32)
    label[wt > 0.5] = 2
    label[tc > 0.5] = 1
    label[et > 0.5] = 3
    return label


BRATS_GLI_PROFILE = DatasetProfile(
    name="brats_gli",
    domain_id=0,
    case_id_prefix="BraTS-GLI-",
    modalities=["t1c", "t1n", "t2f", "t2w"],
    seg_suffix="-seg",
    label_remap={4: 3},
    out_channels=3,
    region_names=["WT", "TC", "ET"],
    tissue_names=["Background", "NCR/NET", "ED", "ET"],
    default_channel_weights=[1.0, 1.0, 1.0],
    seg_to_regions=_seg_to_regions,
    regions_to_label=_regions_to_label,
)

registry.register(BRATS_GLI_PROFILE)
