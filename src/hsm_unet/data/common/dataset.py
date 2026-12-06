from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from hsm_unet.data.augmentations import apply_nnunet_augmentations

import hsm_unet.data.datasets  # noqa: F401
from hsm_unet.data.registry import get as _get_profile
from hsm_unet.data.nifti_loader import load_case as _load_case_nifti_profile

_DEFAULT_PROFILE_NAME = "brats_gli"


def _load_case_nifti(
    case_dir: Path,
    normalize: bool = True,
    profile_name: str = _DEFAULT_PROFILE_NAME,
) -> tuple[np.ndarray, np.ndarray]:
    profile = _get_profile(profile_name)
    return _load_case_nifti_profile(case_dir, profile, normalize=normalize)


def _resize_volume(
    image: np.ndarray,
    mask: np.ndarray,
    target_size: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    img_t = torch.from_numpy(image).float().unsqueeze(0)
    msk_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
    img_t = F.interpolate(img_t, size=target_size, mode="trilinear", align_corners=False)
    msk_t = F.interpolate(msk_t, size=target_size, mode="nearest")
    return img_t.squeeze(0).numpy(), msk_t.squeeze(0).squeeze(0).long().numpy()


class BraTSTrainDataset(Dataset):
    def __init__(
        self,
        root_dir="src/data/preprocessed/train",
        target_size=None,
        crop_size=None,
        random_crop=False,
        center_crop=False,
        return_dist_map=False,
        foreground_prob=0.0,
        label_probabilities: dict[int, float] | None = None,
        augment: bool = False,
        augment_cfg: dict | None = None,
        case_ids: Sequence[str] | None = None,
        profile_name: str = _DEFAULT_PROFILE_NAME,
    ):
        self.root_dir = Path(root_dir)
        if case_ids is not None:
            id_set = set(case_ids)
            self.file_list = sorted(p for p in self.root_dir.glob("*.npz") if p.stem in id_set)
        else:
            self.file_list = sorted(self.root_dir.glob("*.npz"))
        self.target_size = target_size
        self.crop_size = crop_size
        self.random_crop = random_crop
        self.center_crop = center_crop
        self.return_dist_map = bool(return_dist_map)
        self.foreground_prob = max(0.0, min(1.0, float(foreground_prob)))
        self.label_probabilities = self._normalise_label_probabilities(label_probabilities)
        self.augment = bool(augment)
        self.augment_cfg = augment_cfg or {}
        self._profile = _get_profile(profile_name)

        if len(self.file_list) == 0:
            raise FileNotFoundError(f"No .npz files found in {self.root_dir}")

    def __len__(self):
        return len(self.file_list)

    @staticmethod
    def _normalise_label_probabilities(raw):
        if not raw:
            return []
        pairs = []
        for label, weight in raw.items():
            weight = float(weight)
            if weight > 0:
                pairs.append((int(label), weight))
        total = sum(weight for _, weight in pairs)
        if total <= 0:
            return []
        return [(label, weight / total) for label, weight in pairs]

    def _sample_label_foreground(self, mask):
        if not self.label_probabilities:
            return (mask > 0).nonzero(as_tuple=False)
        labels = [label for label, _ in self.label_probabilities]
        probs = torch.tensor(
            [weight for _, weight in self.label_probabilities],
            dtype=torch.float32,
            device=mask.device,
        )
        for _ in range(len(labels)):
            label = labels[int(torch.multinomial(probs, 1).item())]
            fg = (mask == label).nonzero(as_tuple=False)
            if fg.numel() > 0:
                return fg
        return (mask > 0).nonzero(as_tuple=False)

    def _crop_indices(self, shape, crop_size, mask=None):
        _, h, w, d = shape
        ch, cw, cd = crop_size
        if h < ch or w < cw or d < cd:
            return None
        if self.random_crop:
            use_foreground = False
            use_background = False
            if mask is not None and self.foreground_prob > 0.0:
                if torch.rand(1).item() < self.foreground_prob:
                    fg = self._sample_label_foreground(mask)
                    if fg.numel() > 0:
                        use_foreground = True
                else:
                    bg = (mask == 0).nonzero(as_tuple=False)
                    if bg.numel() > 0:
                        use_background = True

            def _sample_start(center, dim, crop):
                if dim == crop:
                    return 0
                min_start = max(0, center - crop + 1)
                max_start = min(center, dim - crop)
                if max_start < min_start:
                    return max(0, min(center - crop // 2, dim - crop))
                if max_start == min_start:
                    return min_start
                return torch.randint(min_start, max_start + 1, (1,)).item()

            if use_foreground:
                idx = fg[torch.randint(0, fg.shape[0], (1,)).item()]
                center_h, center_w, center_d = int(idx[0]), int(idx[1]), int(idx[2])
                sh = _sample_start(center_h, h, ch)
                sw = _sample_start(center_w, w, cw)
                sd = _sample_start(center_d, d, cd)
            elif use_background:
                idx = bg[torch.randint(0, bg.shape[0], (1,)).item()]
                center_h, center_w, center_d = int(idx[0]), int(idx[1]), int(idx[2])
                sh = _sample_start(center_h, h, ch)
                sw = _sample_start(center_w, w, cw)
                sd = _sample_start(center_d, d, cd)
            else:
                sh = torch.randint(0, h - ch + 1, (1,)).item()
                sw = torch.randint(0, w - cw + 1, (1,)).item()
                sd = torch.randint(0, d - cd + 1, (1,)).item()
        else:
            sh = max(0, (h - ch) // 2)
            sw = max(0, (w - cw) // 2)
            sd = max(0, (d - cd) // 2)
        return sh, sw, sd

    def __getitem__(self, idx):
        npz_path = self.file_list[idx]
        data = np.load(npz_path)

        if "mask" not in data:
            raise KeyError(f"[TrainDataset] mask not found in {npz_path}")

        image = torch.from_numpy(data["image"]).float()
        mask = torch.from_numpy(data["mask"]).long()
        dist_map = None
        if self.return_dist_map:
            if "dist_map" not in data:
                raise KeyError(f"[TrainDataset] dist_map not found in {npz_path}")
            dist_map = torch.from_numpy(data["dist_map"]).float()

        if self.crop_size:
            idxs = self._crop_indices(image.shape, self.crop_size, mask=mask)
            if idxs is None:
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=self.crop_size,
                    mode="trilinear",
                    align_corners=False
                ).squeeze(0)
                mask = F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0).float(),
                    size=self.crop_size,
                    mode="nearest"
                ).squeeze(0).squeeze(0).long()
                if dist_map is not None:
                    dist_map = F.interpolate(
                        dist_map.unsqueeze(0),
                        size=self.crop_size,
                        mode="trilinear",
                        align_corners=False,
                    ).squeeze(0)
            else:
                sh, sw, sd = idxs
                ch, cw, cd = self.crop_size
                image = image[:, sh:sh+ch, sw:sw+cw, sd:sd+cd]
                mask = mask[sh:sh+ch, sw:sw+cw, sd:sd+cd]
                if dist_map is not None:
                    dist_map = dist_map[:, sh:sh+ch, sw:sw+cw, sd:sd+cd]
        elif self.target_size:
            image = F.interpolate(
                image.unsqueeze(0),
                size=self.target_size,
                mode="trilinear",
                align_corners=False
            ).squeeze(0)
            mask = F.interpolate(
                mask.unsqueeze(0).unsqueeze(0).float(),
                size=self.target_size,
                mode="nearest"
            ).squeeze(0).squeeze(0).long()
            if dist_map is not None:
                dist_map = F.interpolate(
                    dist_map.unsqueeze(0),
                    size=self.target_size,
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(0)

        mask3 = self._profile.seg_to_regions(mask)
        if isinstance(mask3, np.ndarray):
            mask3 = torch.from_numpy(mask3).float()

        if self.augment:
            image, mask3, dist_map = apply_nnunet_augmentations(
                image,
                mask3,
                dist_map,
                self.augment_cfg,
            )

        if dist_map is not None:
            return image, (mask3, dist_map)
        return image, mask3


class BraTSTestDataset(Dataset):
    def __init__(self, root_dir="src/data/preprocessed/test", target_size=None, crop_size=None, center_crop=False):
        self.root_dir = Path(root_dir)
        self.file_list = sorted(self.root_dir.glob("*.npz"))
        self.target_size = target_size
        self.crop_size = crop_size
        self.center_crop = center_crop

        if len(self.file_list) == 0:
            raise FileNotFoundError(f"No .npz files found in {self.root_dir}")

    def __len__(self):
        return len(self.file_list)

    def _crop_indices(self, shape, crop_size):
        _, h, w, d = shape
        ch, cw, cd = crop_size
        if h < ch or w < cw or d < cd:
            return None
        sh = max(0, (h - ch) // 2)
        sw = max(0, (w - cw) // 2)
        sd = max(0, (d - cd) // 2)
        return sh, sw, sd

    def __getitem__(self, idx):
        npz_path = self.file_list[idx]
        data = np.load(npz_path)

        image = torch.from_numpy(data["image"]).float()
        mask = None

        if self.crop_size:
            idxs = self._crop_indices(image.shape, self.crop_size)
            if idxs is None:
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=self.crop_size,
                    mode="trilinear",
                    align_corners=False
                ).squeeze(0)
            else:
                sh, sw, sd = idxs
                ch, cw, cd = self.crop_size
                image = image[:, sh:sh+ch, sw:sw+cw, sd:sd+cd]
        elif self.target_size:
            image = F.interpolate(
                image.unsqueeze(0),
                size=self.target_size,
                mode="trilinear",
                align_corners=False
            ).squeeze(0)

        return image, mask


class BraTSRawVolumeDataset(Dataset):
    def __init__(
        self,
        raw_root: str | Path,
        split_dir: str = "val",
        case_ids: Sequence[str] | None = None,
        target_size: tuple[int, int, int] | None = None,
        normalize: bool = True,
        profile_name: str = _DEFAULT_PROFILE_NAME,
    ) -> None:
        root = Path(raw_root) / split_dir
        all_cases = sorted(p for p in root.iterdir() if p.is_dir())
        if case_ids is not None:
            id_set = set(case_ids)
            all_cases = [p for p in all_cases if p.name in id_set]
        if not all_cases:
            raise FileNotFoundError(f"No cases found in {root}")
        self.cases = all_cases
        self.target_size = target_size
        self.normalize = normalize
        self._profile = _get_profile(profile_name)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int):
        image_np, mask_np = _load_case_nifti(self.cases[idx], normalize=self.normalize,
                                              profile_name=self._profile.name)
        if self.target_size is not None:
            image_np, mask_np = _resize_volume(image_np, mask_np, self.target_size)
        image_t = torch.from_numpy(image_np).float()
        mask3 = self._profile.seg_to_regions(mask_np)
        mask3_t = torch.from_numpy(mask3).float() if isinstance(mask3, np.ndarray) else mask3
        return image_t, mask3_t


class BraTSRawPatchDataset(Dataset):
    def __init__(
        self,
        raw_root: str | Path,
        split_dir: str = "train",
        case_ids: Sequence[str] | None = None,
        crop_size: tuple[int, int, int] | None = None,
        target_size: tuple[int, int, int] | None = (128, 128, 128),
        random_crop: bool = True,
        foreground_prob: float = 0.33,
        normalize: bool = True,
        return_dist_map: bool = False,
        augment: bool = False,
        augment_cfg: dict | None = None,
        profile_name: str = _DEFAULT_PROFILE_NAME,
    ) -> None:
        root = Path(raw_root) / split_dir
        all_cases = sorted(p for p in root.iterdir() if p.is_dir())
        if case_ids is not None:
            id_set = set(case_ids)
            all_cases = [p for p in all_cases if p.name in id_set]
        if not all_cases:
            raise FileNotFoundError(f"No cases found in {root}")
        self.cases = all_cases
        self.crop_size = crop_size
        self.target_size = target_size
        self.random_crop = random_crop
        self.foreground_prob = foreground_prob
        self.normalize = normalize
        self.return_dist_map = return_dist_map
        self.augment = augment
        self.augment_cfg = augment_cfg or {}
        self._profile = _get_profile(profile_name)

    def __len__(self) -> int:
        return len(self.cases)

    def _crop(self, image: torch.Tensor, mask: torch.Tensor, crop_size: tuple) -> tuple:
        _, h, w, d = image.shape
        ch, cw, cd = crop_size
        if h < ch or w < cw or d < cd:
            image = F.interpolate(image.unsqueeze(0), size=crop_size, mode="trilinear", align_corners=False).squeeze(0)
            mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0), size=crop_size, mode="nearest").squeeze(0).squeeze(0).long()
            return image, mask
        if self.random_crop and self.foreground_prob > 0 and torch.rand(1).item() < self.foreground_prob:
            fg = (mask > 0).nonzero(as_tuple=False)
            if fg.numel() > 0:
                c = fg[torch.randint(len(fg), (1,)).item()]
                sh = max(0, min(int(c[0]) - ch // 2, h - ch))
                sw = max(0, min(int(c[1]) - cw // 2, w - cw))
                sd = max(0, min(int(c[2]) - cd // 2, d - cd))
                return image[:, sh:sh+ch, sw:sw+cw, sd:sd+cd], mask[sh:sh+ch, sw:sw+cw, sd:sd+cd]
        if self.random_crop:
            sh = torch.randint(0, h - ch + 1, (1,)).item()
            sw = torch.randint(0, w - cw + 1, (1,)).item()
            sd = torch.randint(0, d - cd + 1, (1,)).item()
        else:
            sh, sw, sd = (h - ch) // 2, (w - cw) // 2, (d - cd) // 2
        return image[:, sh:sh+ch, sw:sw+cw, sd:sd+cd], mask[sh:sh+ch, sw:sw+cw, sd:sd+cd]

    def __getitem__(self, idx: int):
        image_np, mask_np = _load_case_nifti(self.cases[idx], normalize=self.normalize,
                                              profile_name=self._profile.name)
        image = torch.from_numpy(image_np).float()
        mask = torch.from_numpy(mask_np).long()

        if self.crop_size:
            image, mask = self._crop(image, mask, self.crop_size)
        elif self.target_size:
            image_np2, mask_np2 = _resize_volume(image.numpy(), mask.numpy(), self.target_size)
            image = torch.from_numpy(image_np2).float()
            mask = torch.from_numpy(mask_np2).long()

        mask3 = self._profile.seg_to_regions(mask)
        dist_map = None
        if self.return_dist_map:
            from hsm_unet.data.common.volume_ops import compute_dist_map
            dist_map = torch.from_numpy(compute_dist_map(mask.numpy())).float()

        if self.augment:
            image, mask3, dist_map = apply_nnunet_augmentations(image, mask3, dist_map, self.augment_cfg)

        if self.return_dist_map and dist_map is not None:
            return image, (mask3, dist_map)
        return image, mask3
