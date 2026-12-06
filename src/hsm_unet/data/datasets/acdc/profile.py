from __future__ import annotations

from hsm_unet.data.profile import DatasetProfile
from hsm_unet.data import registry
from hsm_unet.data.common._helpers import label_from_regions, regions_from_label_groups


def _seg_to_regions(seg):
    return regions_from_label_groups(seg, [(1,), (2,), (3,)])


def _regions_to_label(rv, myo, lv):
    return label_from_regions(rv, myo, lv, labels=[1, 2, 3])


ACDC_PROFILE = DatasetProfile(
    name="acdc",
    domain_id=3,
    case_id_prefix="patient",
    modalities=["image"],
    seg_suffix="_gt",
    label_remap={},
    out_channels=3,
    region_names=["RV", "MYO", "LV"],
    tissue_names=["Background", "Right Ventricle", "Myocardium", "Left Ventricle"],
    default_channel_weights=[1.0, 1.0, 1.0],
    seg_to_regions=_seg_to_regions,
    regions_to_label=_regions_to_label,
)

registry.register(ACDC_PROFILE)
