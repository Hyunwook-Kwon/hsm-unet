from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    dataset: str
    input_mode: str
    in_channels: int
    num_classes: int
    hidden_channels: int
    context_slices: int
    epoch: int
    base_dim: int = 32
    architecture: str = "hsm_unet"


def save_checkpoint(model: nn.Module, path: Path, metadata: CheckpointMetadata) -> None:
    payload = {"state_dict": model.state_dict(), "metadata": asdict(metadata)}
    torch.save(payload, path)


def read_checkpoint_metadata(path: Path) -> CheckpointMetadata:
    return _parse_metadata(torch.load(path, map_location="cpu", weights_only=False)["metadata"])


def load_checkpoint(model: nn.Module, path: Path) -> CheckpointMetadata:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    _ = model.load_state_dict(raw["state_dict"])
    return _parse_metadata(raw["metadata"])


def _parse_metadata(metadata: Mapping[str, str | int]) -> CheckpointMetadata:
    return CheckpointMetadata(
        dataset=str(metadata["dataset"]),
        input_mode=str(metadata["input_mode"]),
        in_channels=int(metadata["in_channels"]),
        num_classes=int(metadata["num_classes"]),
        hidden_channels=int(metadata["hidden_channels"]),
        context_slices=int(metadata["context_slices"]),
        epoch=int(metadata["epoch"]),
        base_dim=int(metadata.get("base_dim", 32)),
        architecture=str(metadata.get("architecture", "hsm_unet")),
    )
