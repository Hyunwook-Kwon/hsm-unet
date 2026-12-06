import yaml
from pathlib import Path
from copy import deepcopy

def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def merge_dicts(base: dict, update: dict) -> dict:
    merged = deepcopy(base)
    for k, v in update.items():
        if (
            k in merged
            and isinstance(merged[k], dict)
            and isinstance(v, dict)
        ):
            merged[k] = merge_dicts(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def _auto_cast_value(v) -> bool | float | int | str | dict | list:
    if isinstance(v, str):
        if v.lower() in ["true", "false"]:
            return v.lower() == "true"
        try:
            if "." in v or "e" in v or "E" in v:
                return float(v)
            return int(v)
        except ValueError:
            return v
    elif isinstance(v, dict):
        return {k: _auto_cast_value(val) for k, val in v.items()}
    elif isinstance(v, list):
        return [_auto_cast_value(val) for val in v]
    return v


def load_config(cfg_path: str | Path) -> dict:
    cfg_path = Path(cfg_path).resolve()
    cfg = load_yaml(cfg_path)

    if "_base_" in cfg:
        base_files = cfg["_base_"]
        if isinstance(base_files, str):
            base_files = [base_files]

        merged = {}
        for base in base_files:
            base_path = (cfg_path.parent / base).resolve()
            base_cfg = load_config(base_path)
            merged = merge_dicts(merged, base_cfg)

        cfg = merge_dicts(merged, {k: v for k, v in cfg.items() if k != "_base_"})

    cfg = _auto_cast_value(cfg)

    return cfg  # type: ignore
