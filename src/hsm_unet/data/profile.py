from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class DatasetProfile:
    name: str

    domain_id: int

    case_id_prefix: str

    modalities: list[str]

    seg_suffix: str

    label_remap: dict[int, int]

    out_channels: int

    region_names: list[str]

    tissue_names: list[str]

    default_channel_weights: list[float]

    seg_to_regions: Callable

    regions_to_label: Callable

