from __future__ import annotations

from .profile import DatasetProfile

_REGISTRY: dict[str, DatasetProfile] = {}


def register(profile: DatasetProfile) -> None:
    _REGISTRY[profile.name] = profile


def get(name: str) -> DatasetProfile:
    if name not in _REGISTRY:
        available = sorted(_REGISTRY) or ["(none registered yet)"]
        raise KeyError(
            f"Unknown dataset profile: '{name}'. "
            f"Available: {available}. "
            "Import hsm_unet.data.datasets to trigger auto-registration."
        )
    return _REGISTRY[name]


def list_profiles() -> list[str]:
    return sorted(_REGISTRY)
