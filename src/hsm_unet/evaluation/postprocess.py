from __future__ import annotations

import numpy as np
from scipy import ndimage


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def regions_to_label(probabilities: np.ndarray, profile, thresholds, cleanup) -> np.ndarray:
    thresholds = np.asarray(thresholds, dtype=np.float32)
    if thresholds.size not in {1, len(profile.region_names)}:
        raise ValueError("inference.thresholds must contain one value or one per region")
    unknown = set(cleanup) - set(profile.region_names)
    if unknown:
        raise ValueError(f"Unknown largest-component regions: {sorted(unknown)}")
    regions = probabilities >= thresholds.reshape(-1, 1, 1, 1)
    for name in cleanup:
        index = profile.region_names.index(name)
        regions[index] = largest_component(regions[index])
    return profile.regions_to_label(*regions).astype(np.uint8)
