from __future__ import annotations

from pathlib import Path
from typing import Any

import hsm_unet.data.datasets  # noqa: F401
from hsm_unet.data.registry import list_profiles
from hsm_unet.utils.config_parser import load_config

_CURVES = ("hilbert", "morton", "raster")


class ConfigError(ValueError):
    pass


def _err(path: Path, message: str) -> ConfigError:
    return ConfigError(f"[Config:{path}] {message}")


def validate_config(cfg: dict[str, Any], cfg_path: str | Path) -> None:
    path = Path(cfg_path)
    if not isinstance(cfg, dict):
        raise _err(path, "root config must be a mapping")
    if "data" not in cfg or not isinstance(cfg.get("data"), dict):
        raise _err(path, "missing required section: data")
    if "model" not in cfg or not isinstance(cfg.get("model"), dict):
        raise _err(path, "missing required section: model")
    if "seed" not in cfg.get("experiment", {}):
        raise _err(path, "missing required key: experiment.seed")

    dataset_type = str(cfg["data"].get("dataset_type", "brats_gli")).strip().lower()
    known = list_profiles()
    if dataset_type not in known:
        raise _err(
            path,
            f"data.dataset_type '{dataset_type}' is not registered. Known profiles: {known}",
        )

    model_cfg = cfg["model"]
    if "max_groups" not in model_cfg:
        raise _err(path, "missing required key: model.max_groups")
    if "serialization_curve" not in model_cfg:
        raise _err(path, "missing required key: model.serialization_curve")

    curve = str(model_cfg["serialization_curve"]).lower()
    if curve not in _CURVES:
        raise _err(path, f"model.serialization_curve must be one of: {', '.join(_CURVES)}")
    if str(model_cfg.get("mamba_curve", curve)).lower() not in _CURVES:
        raise _err(path, f"model.mamba_curve must be one of: {', '.join(_CURVES)}")

    if not bool(model_cfg.get("use_hsm", True)) and bool(
        model_cfg.get("use_hsm_multiscale", False)
    ):
        raise _err(path, "model.use_hsm_multiscale requires model.use_hsm=true")

    bottleneck_blocks = int(model_cfg.get("num_bottleneck_blocks", 1))
    if bool(model_cfg.get("use_mamba_bottleneck", True)) and bottleneck_blocks < 1:
        raise _err(
            path,
            "model.num_bottleneck_blocks must be >= 1 when model.use_mamba_bottleneck=true",
        )


def load_resolved_config(cfg_path: str | Path) -> dict[str, Any]:
    path = Path(cfg_path).resolve()
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        cfg = load_config(path)
    except FileNotFoundError as exc:
        raise ConfigError(f"[Config:{path}] base inheritance failed: {exc}") from exc
    validate_config(cfg, path)
    cfg["experiment"]["config_path"] = str(path)
    return cfg
