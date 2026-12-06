import copy
import hashlib
import inspect
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm as std_tqdm
try:
    from tqdm.auto import tqdm as auto_tqdm
except Exception:  # pragma: no cover
    auto_tqdm = std_tqdm
try:
    from tqdm.notebook import tqdm as notebook_tqdm
except Exception:  # pragma: no cover
    notebook_tqdm = std_tqdm

from hsm_unet.models.blocks.sinkhorn import SoftPermutationLayer
from hsm_unet.utils.losses import build_dynamic_loss, build_loss
from hsm_unet.utils.logger import setup_logger
from hsm_unet.utils.metrics import compute_metrics
from hsm_unet.utils.seed import set_seed

try:
    from torch.amp import GradScaler as _GradScaler, autocast as _autocast

    _AMP_HAS_DEVICE_TYPE = True
except ImportError:  # pragma: no cover
    from torch.cuda.amp import GradScaler as _GradScaler, autocast as _autocast

    _AMP_HAS_DEVICE_TYPE = False


def _make_grad_scaler(device_type: str, enabled: bool):
    if _AMP_HAS_DEVICE_TYPE:
        return _GradScaler(device_type, enabled=enabled)
    return _GradScaler(enabled=enabled)


def _amp_autocast(device_type: str, dtype, enabled: bool):
    if not enabled:
        return nullcontext()
    if _AMP_HAS_DEVICE_TYPE:
        return _autocast(device_type=device_type, dtype=dtype, enabled=enabled)
    if device_type != "cuda":
        return nullcontext()
    return _autocast(dtype=dtype, enabled=enabled)


def _normalize_metric_name(name: str | None, default: str) -> str:
    value = str(name or default).strip().lower().replace("-", "_")
    return value or default


def _metric_mode(metric_name: str, explicit_mode: str | None = None) -> str:
    if explicit_mode:
        mode = str(explicit_mode).strip().lower()
        if mode in {"min", "max"}:
            return mode
    if metric_name in {"loss", "mean_loss", "mean_region_hd95"} or metric_name.endswith("_hd95"):
        return "min"
    return "max"


def _metric_improved(candidate: float, best: float, mode: str) -> bool:
    if not np.isfinite(candidate):
        return False
    if mode == "min":
        return candidate < best
    return candidate > best


def _initial_metric_best(mode: str) -> float:
    return float("inf") if mode == "min" else float("-inf")


def _resolve_region_metric(region_values: list[float] | np.ndarray | None, index: int) -> float:
    if region_values is None or len(region_values) <= index:
        return float("nan")
    return float(region_values[index])


def _region_metric_key(region_name: str, suffix: str) -> str:
    key = str(region_name).strip().lower().replace("-", "_").replace(" ", "_")
    return f"{key}_{suffix}"


def _can_stop_early(epoch: int, min_epoch: int, wait: int, patience: int) -> bool:
    return int(epoch) >= int(min_epoch) and int(wait) >= int(patience)


class Trainer:
    def __init__(self, cfg, model, train_loader, val_loader, optimizer, scheduler=None):
        self.cfg = cfg
        self.model = model
        loss_cfg = cfg.get("loss", {})
        total_epochs = cfg["experiment"].get("total_epochs", cfg.get("epochs", 100))
        self.use_dynamic_loss = loss_cfg.get("use_dynamic", True)
        self.aux_weight = loss_cfg.get("aux_weight", 0.4)
        if self.use_dynamic_loss:
            dynamic_loss = build_dynamic_loss(cfg, total_epochs=total_epochs)
            self.loss_fn = lambda pred, target, epoch: dynamic_loss(pred, target, epoch)
        else:
            base_loss = build_loss(cfg)
            self.loss_fn = lambda pred, target, epoch: base_loss(pred, target)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_threshold = float(cfg.get("validation", {}).get("threshold", 0.5))

        set_seed(cfg["experiment"]["seed"])
        requested_device = str(cfg.get("device", "cuda")).strip().lower()
        if not requested_device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(
                "Trainer requires CUDA for the current HSM/Mamba model path. "
                "mamba_ssm/causal_conv1d kernels are CUDA-only, so CPU execution is not supported."
            )
        self.device = torch.device(requested_device)
        self.model.to(self.device)
        exp_dir = Path(cfg["experiment"].get("output_dir", f"experiments/{cfg['experiment']['id']}"))
        exp_dir.mkdir(parents=True, exist_ok=True)
        self.exp_dir = exp_dir
        self.logger = setup_logger(exp_dir / "logs", name="trainer")
        amp_cfg = cfg.get("amp", {}) if isinstance(cfg, dict) else {}
        amp_enabled = bool(amp_cfg.get("enabled", True))
        amp_dtype_raw = str(amp_cfg.get("dtype", "float16")).lower()
        if amp_dtype_raw in ("bf16", "bfloat16"):
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16

        self.use_amp = torch.cuda.is_available() and amp_enabled
        self.amp_device = "cuda" if torch.cuda.is_available() else "cpu"
        scaler_enabled = self.use_amp and self.amp_dtype == torch.float16
        self.scaler = _make_grad_scaler(self.amp_device, enabled=scaler_enabled)
        train_cfg = cfg.get("train", {}) if isinstance(cfg, dict) else {}
        self.accumulation_steps = max(1, int(train_cfg.get("accumulation_steps", 1)))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 0.0))
        self.report_model_stats = bool(train_cfg.get("report_model_stats", True))
        self.report_flops = bool(train_cfg.get("report_flops", False))
        self.resume_override_metrics = bool(train_cfg.get("resume_override_metrics", False))
        self.selection_metric = _normalize_metric_name(
            train_cfg.get("selection_metric"),
            default="mean_region_dice",
        )
        self.selection_mode = _metric_mode(
            self.selection_metric,
            explicit_mode=train_cfg.get("selection_mode"),
        )
        self.early_stop_metric = _normalize_metric_name(
            train_cfg.get("early_stop_metric"),
            default="loss",
        )
        self.early_stop_mode = _metric_mode(
            self.early_stop_metric,
            explicit_mode=train_cfg.get("early_stop_mode"),
        )
        self.early_stop_min_epochs = max(1, int(train_cfg.get("early_stop_min_epochs", 1)))
        self.patience = int(train_cfg.get("patience", cfg.get("patience", 5)))
        self.base_lr = float(cfg.get("lr", 0.0))
        if self.optimizer.param_groups:
            self.base_lr = float(self.optimizer.param_groups[0].get("lr", self.base_lr))
        self.lr_rewarm_start = None
        self.lr_rewarm_end = None
        self.lr_rewarm_lr = None
        self.lr_rewarm_scale = None
        rewarm_cfg = train_cfg.get("lr_rewarm", {}) if isinstance(train_cfg, dict) else {}
        if isinstance(rewarm_cfg, dict) and rewarm_cfg:
            start_epoch = rewarm_cfg.get("start_epoch")
            end_epoch = rewarm_cfg.get("end_epoch")
            rewarm_lr = rewarm_cfg.get("lr")
            rewarm_scale = rewarm_cfg.get("scale", rewarm_cfg.get("factor"))
            if start_epoch is None or end_epoch is None:
                self.logger.warning("[LR] lr_rewarm requires start_epoch and end_epoch; ignoring.")
            else:
                try:
                    start_epoch = int(start_epoch)
                    end_epoch = int(end_epoch)
                    if start_epoch < 1 or end_epoch < start_epoch:
                        raise ValueError
                    self.lr_rewarm_start = start_epoch
                    self.lr_rewarm_end = end_epoch
                    if rewarm_lr is not None:
                        self.lr_rewarm_lr = float(rewarm_lr)
                    elif rewarm_scale is not None:
                        self.lr_rewarm_scale = float(rewarm_scale)
                    else:
                        self.logger.warning("[LR] lr_rewarm missing lr or scale; ignoring.")
                except (TypeError, ValueError):
                    self.logger.warning("[LR] Invalid lr_rewarm settings; ignoring.")
        self.sinkhorn_temp_start = None
        self.sinkhorn_temp_end = None
        self.sinkhorn_temp_start_epoch = None
        self.sinkhorn_temp_end_epoch = None
        self.sinkhorn_temp_schedule = "linear"
        self.sinkhorn_temp_last = None
        sinkhorn_cfg = train_cfg.get("sinkhorn_temperature", {}) if isinstance(train_cfg, dict) else {}
        if isinstance(sinkhorn_cfg, dict) and sinkhorn_cfg:
            start = sinkhorn_cfg.get("start")
            end = sinkhorn_cfg.get("end")
            start_epoch = sinkhorn_cfg.get("start_epoch", 1)
            end_epoch = sinkhorn_cfg.get("end_epoch", start_epoch)
            schedule = str(sinkhorn_cfg.get("schedule", "linear")).lower()
            try:
                if start is None or end is None:
                    raise ValueError
                start = float(start)
                end = float(end)
                start_epoch = int(start_epoch)
                end_epoch = int(end_epoch)
                if start <= 0 or end <= 0 or start_epoch < 1 or end_epoch < start_epoch:
                    raise ValueError
                if schedule not in ("linear", "cosine", "exp"):
                    self.logger.warning(
                        f"[Sinkhorn] Unknown schedule '{schedule}', using linear."
                    )
                    schedule = "linear"
                self.sinkhorn_temp_start = start
                self.sinkhorn_temp_end = end
                self.sinkhorn_temp_start_epoch = start_epoch
                self.sinkhorn_temp_end_epoch = end_epoch
                self.sinkhorn_temp_schedule = schedule
            except (TypeError, ValueError):
                self.logger.warning(
                    "[Sinkhorn] Invalid sinkhorn_temperature config; ignoring."
                )

        ema_cfg = cfg.get("ema", {}) if isinstance(cfg, dict) else {}
        self.use_ema = bool(ema_cfg.get("enabled", False))
        self.ema_decay = float(ema_cfg.get("decay", 0.999))
        self.ema_update_every = max(1, int(ema_cfg.get("update_every", 1)))
        self.ema_start_step = max(0, int(ema_cfg.get("start_step", 0)))
        self.ema_start_epoch = max(0, int(ema_cfg.get("start_epoch", 0)))
        self.ema_use_for_eval = bool(ema_cfg.get("use_for_eval", True))
        self.ema_device = ema_cfg.get("device", self.device.type)
        self.ema_best_from = str(ema_cfg.get("best_from", "model")).lower()
        if self.ema_best_from not in ("model", "ema"):
            self.logger.warning(
                f"[EMA] Unknown best_from='{self.ema_best_from}'. Falling back to 'model'."
            )
            self.ema_best_from = "model"
        self.ema_model = None
        self.ema_num_updates = 0
        self.current_epoch = 0
        if self.use_ema:
            self._init_ema()

        consistency_cfg = cfg.get("consistency", {}) if isinstance(cfg, dict) else {}
        self.consistency_enabled = bool(consistency_cfg.get("enabled", False))
        self.consistency_weight = float(consistency_cfg.get("weight", 0.0))
        self.consistency_warmup_epochs = max(0, int(consistency_cfg.get("warmup_epochs", 0)))
        self.consistency_start_epoch = max(0, int(consistency_cfg.get("start_epoch", 0)))
        self.consistency_loss_type = str(consistency_cfg.get("loss", "mse")).lower()
        self.consistency_use_ema = bool(consistency_cfg.get("use_ema", True))
        if self.consistency_enabled and self.consistency_weight <= 0:
            self.logger.warning("[Consistency] weight <= 0; disabling consistency loss.")
            self.consistency_enabled = False
        if self.consistency_enabled and self.consistency_use_ema and not self.use_ema:
            self.logger.warning("[Consistency] EMA disabled; disabling consistency loss.")
            self.consistency_enabled = False
        if (
            self.consistency_enabled
            and self.consistency_use_ema
            and self.ema_model is not None
            and next(self.ema_model.parameters()).device.type != self.device.type
        ):
            self.logger.warning("[Consistency] EMA model device mismatch; disabling consistency loss.")
            self.consistency_enabled = False
        if self.consistency_loss_type not in ("mse", "kl"):
            self.logger.warning("[Consistency] Unsupported loss. Falling back to mse.")
            self.consistency_loss_type = "mse"

        self.best_loss = float("inf")
        self.best_dice = 0.0
        self.best_checkpoint_path = None
        self.best_selection_value = _initial_metric_best(self.selection_mode)
        self.early_best_value = _initial_metric_best(self.early_stop_mode)
        self.early_best_loss = float("inf")
        self.early_wait = 0
        self._resume_epoch = 0

        import hsm_unet.data.datasets  # noqa: F401
        from hsm_unet.data.registry import get as _get_profile
        _dataset_type = str(cfg.get("data", {}).get("dataset_type", "brats_gli"))
        try:
            _profile = _get_profile(_dataset_type)
            self.region_names = _profile.region_names
            self.tissue_names = _profile.tissue_names
        except KeyError:
            self.region_names = ["WT", "TC", "ET"]
            self.tissue_names = ["Background", "NCR/NET", "ED", "ET"]

        exp_cfg = cfg.get("experiment", {}) if isinstance(cfg, dict) else {}
        self.tqdm_disable = bool(exp_cfg.get("disable_tqdm", False))
        self.tqdm_mininterval = float(exp_cfg.get("tqdm_mininterval", 1.0))
        self.tqdm_miniters = int(exp_cfg.get("tqdm_miniters", 0))
        self.tqdm_dynamic_miniters = bool(exp_cfg.get("tqdm_dynamic_miniters", True))
        self.tqdm_leave = bool(exp_cfg.get("tqdm_leave", False))
        tqdm_mode = str(exp_cfg.get("tqdm_mode", "std")).lower()
        if tqdm_mode == "notebook":
            self.tqdm = notebook_tqdm
            self.tqdm_file = None
        elif tqdm_mode == "auto":
            self.tqdm = auto_tqdm
            self.tqdm_file = None
        else:
            self.tqdm = std_tqdm
            self.tqdm_file = sys.stderr
        self._tqdm_allowed = None

        sig = inspect.signature(self.model.forward)
        self.supports_aux = "return_aux" in sig.parameters
        self.supports_domain = "domain_id" in sig.parameters

        val_cfg = cfg.get("validation", {}) if isinstance(cfg, dict) else {}
        self.val_interval = max(1, int(val_cfg.get("interval", 1)))
        self.val_interval_after_epoch = None
        self.val_interval_after = None
        if isinstance(val_cfg, dict):
            after_epoch = val_cfg.get("interval_after_epoch")
            after_interval = val_cfg.get("interval_after")
            if after_epoch is not None or after_interval is not None:
                if after_epoch is None or after_interval is None:
                    self.logger.warning(
                        "[Validation] interval_after_epoch/interval_after must be set together; ignoring."
                    )
                else:
                    try:
                        after_epoch = int(after_epoch)
                        after_interval = int(after_interval)
                        if after_epoch < 1 or after_interval < 1:
                            raise ValueError
                        self.val_interval_after_epoch = after_epoch
                        self.val_interval_after = after_interval
                    except (TypeError, ValueError):
                        self.logger.warning(
                            "[Validation] Invalid interval_after settings; ignoring."
                        )
        sw_cfg = val_cfg.get("sliding_window", {}) if isinstance(val_cfg, dict) else {}
        self.val_use_sliding_window = bool(sw_cfg.get("enabled", False))
        patch_size = sw_cfg.get("patch_size")
        if patch_size is not None:
            self.val_window_patch = tuple(int(v) for v in patch_size)
        else:
            self.val_window_patch = None
        self.val_window_overlap = float(sw_cfg.get("overlap", 0.5))
        self.val_window_accum_device = sw_cfg.get("accum_device", self.device.type)
        if self.val_use_sliding_window and not self.val_window_patch:
            self.logger.warning("[Validation] sliding_window enabled but patch_size missing; disabling.")
            self.val_use_sliding_window = False
        tta_cfg = val_cfg.get("tta", False) if isinstance(val_cfg, dict) else False
        if isinstance(tta_cfg, dict):
            self.val_use_tta = bool(tta_cfg.get("enabled", False))
            axes = tta_cfg.get("axes", [3, 4])
        else:
            self.val_use_tta = bool(tta_cfg)
            axes = val_cfg.get("tta_axes", [3, 4]) if isinstance(val_cfg, dict) else [3, 4]
        self.val_tta_axes = tuple(int(a) for a in axes) if axes else ()

        resume_path = train_cfg.get("resume_from") if isinstance(train_cfg, dict) else None
        if resume_path:
            self.load_checkpoint(str(resume_path))
        self._save_run_artifacts()

        self.default_domain_id = None
        if self.supports_domain:
            try:
                import hsm_unet.data.datasets  # noqa: F401
                from hsm_unet.data.registry import get as _get_profile
                dataset_type = str(cfg.get("data", {}).get("dataset_type", "brats_gli")).strip().lower()
                self.default_domain_id = int(_get_profile(dataset_type).domain_id)
            except Exception:
                self.default_domain_id = None

    def _tqdm_iter(self, iterable, **kwargs):
        if self._tqdm_allowed is None:
            try:
                sig = inspect.signature(self.tqdm)
                self._tqdm_allowed = set(sig.parameters.keys())
            except (TypeError, ValueError):
                self._tqdm_allowed = set()
        filtered = {
            k: v
            for k, v in kwargs.items()
            if k in self._tqdm_allowed and v is not None
        }
        return self.tqdm(iterable, **filtered)

    def _get_val_interval(self, epoch):
        interval = self.val_interval
        if self.val_interval_after_epoch is not None and self.val_interval_after is not None:
            if epoch >= self.val_interval_after_epoch:
                interval = self.val_interval_after
        return max(1, int(interval))

    def _apply_lr_rewarm(self, epoch: int) -> None:
        if self.lr_rewarm_start is None or self.lr_rewarm_end is None:
            return
        if epoch < self.lr_rewarm_start or epoch > self.lr_rewarm_end:
            return
        if self.lr_rewarm_lr is None and self.lr_rewarm_scale is None:
            return
        lr = self.lr_rewarm_lr
        if lr is None:
            lr = self.base_lr * self.lr_rewarm_scale
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.logger.info(f"[LR] Rewarm override: {lr:.6f} (epoch {epoch}).")

    def _compute_sinkhorn_temperature(self, epoch: int) -> float | None:
        if self.sinkhorn_temp_start is None or self.sinkhorn_temp_end is None:
            return None
        start = self.sinkhorn_temp_start
        end = self.sinkhorn_temp_end
        start_epoch = self.sinkhorn_temp_start_epoch
        end_epoch = self.sinkhorn_temp_end_epoch
        if start_epoch is None or end_epoch is None:
            return None
        if epoch <= start_epoch:
            return start
        if epoch >= end_epoch:
            return end
        ratio = float(epoch - start_epoch) / float(end_epoch - start_epoch)
        if self.sinkhorn_temp_schedule == "cosine":
            return end + (start - end) * 0.5 * (1.0 + np.cos(np.pi * ratio))
        if self.sinkhorn_temp_schedule == "exp":
            return start * ((end / start) ** ratio)
        return start + (end - start) * ratio

    def _set_sinkhorn_temperature(self, temperature: float) -> int:
        count = 0
        for module in self.model.modules():
            if isinstance(module, SoftPermutationLayer):
                module.set_temperature(temperature)
                count += 1
        return count

    def _apply_sinkhorn_temperature(self, epoch: int) -> None:
        temperature = self._compute_sinkhorn_temperature(epoch)
        if temperature is None:
            return
        if self.sinkhorn_temp_last is not None and abs(temperature - self.sinkhorn_temp_last) < 1e-6:
            return
        count = self._set_sinkhorn_temperature(temperature)
        self.sinkhorn_temp_last = temperature
        if count > 0:
            self.logger.info(
                f"[Sinkhorn] temperature={temperature:.6f} (epoch {epoch}, modules={count})."
            )
        else:
            self.logger.warning("[Sinkhorn] No SoftPermutationLayer modules found.")

    def _stats_input_shape(self) -> tuple[int, int, int, int] | None:
        data_cfg = self.cfg.get("data", {}) if isinstance(self.cfg, dict) else {}
        model_cfg = self.cfg.get("model", {}) if isinstance(self.cfg, dict) else {}
        in_ch = int(model_cfg.get("in_channels", 4))
        size = data_cfg.get("crop_size") or data_cfg.get("target_size")
        if isinstance(size, (list, tuple)) and len(size) == 3:
            h, w, d = (int(v) for v in size)
            return (in_ch, d, h, w)
        val_cfg = self.cfg.get("validation", {}) if isinstance(self.cfg, dict) else {}
        sw_cfg = val_cfg.get("sliding_window", {}) if isinstance(val_cfg, dict) else {}
        patch = sw_cfg.get("patch_size")
        if isinstance(patch, (list, tuple)) and len(patch) == 3:
            h, w, d = (int(v) for v in patch)
            return (in_ch, d, h, w)
        return None

    def _log_model_stats(self, tag: str) -> None:
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(
            f"[Stats:{tag}] params_total={total_params:,} params_trainable={trainable_params:,}"
        )
        if not self.report_flops:
            return
        input_shape = self._stats_input_shape()
        if input_shape is None:
            self.logger.warning("[Stats] FLOPs skipped: input shape not available.")
            return
        try:
            from ptflops import get_model_complexity_info
        except Exception as exc:
            self.logger.warning(f"[Stats] ptflops not available: {exc}")
            return
        flops_device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model_copy = copy.deepcopy(self.model).to(flops_device)
            model_copy.eval()
            macs, params = get_model_complexity_info(
                model_copy,
                input_shape,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            )
            if macs is None:
                self.logger.warning("[Stats] FLOPs compute failed: macs is None.")
                return
            flops = macs * 2.0
            self.logger.info(
                f"[Stats:{tag}] macs={macs:.3e} flops={flops:.3e} (input={input_shape}, device={flops_device})"
            )
        except Exception as exc:
            self.logger.warning(f"[Stats] FLOPs compute failed: {exc}")

    def _compute_loss(self, outputs, masks, epoch):
        mask, dist_map = self._split_masks(masks)
        if isinstance(outputs, tuple):
            main_logits = outputs[0]
            aux_logits = list(outputs[1:])
        else:
            main_logits, aux_logits = outputs, []

        if dist_map is not None:
            total_loss = self.loss_fn(main_logits, (mask, dist_map), epoch)
        else:
            total_loss = self.loss_fn(main_logits, mask, epoch)

        if aux_logits:
            aux_losses = []
            for aux in aux_logits:
                if mask.ndim == 5:
                    target_down = F.interpolate(mask.float(), size=aux.shape[2:], mode="nearest")
                else:
                    target_down = (
                        F.interpolate(mask.unsqueeze(1).float(), size=aux.shape[2:], mode="nearest")
                        .squeeze(1)
                        .long()
                    )
                aux_losses.append(self.loss_fn(aux, target_down, epoch))
            total_loss = total_loss + self.aux_weight * (sum(aux_losses) / len(aux_losses))
        return total_loss

    @staticmethod
    def _split_masks(masks):
        if isinstance(masks, (tuple, list)) and len(masks) == 2:
            return masks[0], masks[1]
        return masks, None

    def _to_device(self, data):
        if isinstance(data, (tuple, list)):
            return tuple(self._to_device(item) for item in data)
        return data.to(self.device)

    @staticmethod
    def _has_nonfinite(tensor):
        return torch.is_tensor(tensor) and not torch.isfinite(tensor).all().item()

    def _init_ema(self):
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        if self.ema_device:
            self.ema_model.to(self.ema_device)
        if self.ema_use_for_eval and self.ema_model is not None:
            ema_device = next(self.ema_model.parameters()).device
            if ema_device.type != self.device.type:
                self.logger.warning(
                    "[EMA] ema.device differs from training device; disabling EMA eval."
                )
                self.ema_use_for_eval = False

    def _update_ema(self):
        if not self.use_ema or self.ema_model is None:
            return
        if self.current_epoch < self.ema_start_epoch:
            return
        self.ema_num_updates += 1
        if self.ema_num_updates < self.ema_start_step:
            return
        if self.ema_num_updates % self.ema_update_every != 0:
            return
        decay = self.ema_decay
        model_state = self.model.state_dict()
        ema_state = self.ema_model.state_dict()
        with torch.no_grad():
            for k, ema_v in ema_state.items():
                model_v = model_state.get(k)
                if model_v is None:
                    continue
                if ema_v.device != model_v.device:
                    model_v = model_v.to(ema_v.device)
                if torch.is_floating_point(ema_v):
                    ema_v.mul_(decay).add_(model_v, alpha=1.0 - decay)
                else:
                    ema_v.copy_(model_v)

    def _consistency_weight(self, epoch: int) -> float:
        if not self.consistency_enabled:
            return 0.0
        if epoch < self.consistency_start_epoch:
            return 0.0
        if self.consistency_warmup_epochs <= 0:
            return self.consistency_weight
        ramp_epoch = max(0, epoch - self.consistency_start_epoch)
        ramp = min(1.0, float(ramp_epoch) / float(self.consistency_warmup_epochs))
        return self.consistency_weight * ramp

    def _consistency_loss(self, images, masks, student_logits, epoch: int):
        if not self.consistency_enabled:
            return None
        weight = self._consistency_weight(epoch)
        if weight <= 0.0:
            return None
        if self.consistency_use_ema:
            if self.ema_model is None or epoch < self.ema_start_epoch:
                return None
            teacher_model = self.ema_model
        else:
            teacher_model = self.model
        domain_id = None
        if self.supports_domain and self.default_domain_id is not None:
            domain_id = torch.full(
                (images.shape[0],),
                self.default_domain_id,
                dtype=torch.long,
                device=images.device,
            )
        with torch.no_grad():
            if self.supports_aux:
                teacher_outputs = teacher_model(
                    images,
                    return_aux=True,
                    **({"domain_id": domain_id} if domain_id is not None else {}),
                )
            else:
                teacher_outputs = teacher_model(
                    images,
                    **({"domain_id": domain_id} if domain_id is not None else {}),
                )
            teacher_logits = teacher_outputs[0] if isinstance(teacher_outputs, tuple) else teacher_outputs
        if self._has_nonfinite(teacher_logits):
            return None

        mask, _ = self._split_masks(masks)
        is_multilabel = mask.ndim == 5 and mask.dtype != torch.long
        if is_multilabel:
            student_prob = torch.sigmoid(student_logits)
            teacher_prob = torch.sigmoid(teacher_logits)
            cons = F.mse_loss(student_prob, teacher_prob)
        else:
            student_prob = torch.softmax(student_logits, dim=1)
            teacher_prob = torch.softmax(teacher_logits, dim=1)
            if self.consistency_loss_type == "kl":
                cons = F.kl_div(torch.log(student_prob.clamp_min(1e-8)), teacher_prob, reduction="batchmean")
            else:
                cons = F.mse_loss(student_prob, teacher_prob)
        return weight * cons

    @staticmethod
    def _sliding_starts(dim: int, window: int, stride: int):
        if dim <= window:
            return [0]
        starts = list(range(0, dim - window + 1, stride))
        if starts[-1] != dim - window:
            starts.append(dim - window)
        return starts

    def _sliding_window_inference(self, images: torch.Tensor, model, domain_id: torch.Tensor | None = None) -> torch.Tensor:
        if self.val_window_patch is None:
            raise RuntimeError("Sliding window patch size is not configured.")
        b, _, d, h, w = images.shape
        if b != 1:
            raise ValueError("Sliding window inference expects batch_size=1.")

        patch_d, patch_h, patch_w = self.val_window_patch
        pad_d = max(0, patch_d - d)
        pad_h = max(0, patch_h - h)
        pad_w = max(0, patch_w - w)
        if pad_d or pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h, 0, pad_d))
            d, h, w = images.shape[-3:]

        stride_d = max(1, int(patch_d * (1.0 - self.val_window_overlap)))
        stride_h = max(1, int(patch_h * (1.0 - self.val_window_overlap)))
        stride_w = max(1, int(patch_w * (1.0 - self.val_window_overlap)))

        starts_d = self._sliding_starts(d, patch_d, stride_d)
        starts_h = self._sliding_starts(h, patch_h, stride_h)
        starts_w = self._sliding_starts(w, patch_w, stride_w)

        accum_device = torch.device(self.val_window_accum_device)
        out = None
        count = None

        for sd in starts_d:
            for sh in starts_h:
                for sw in starts_w:
                    patch = images[:, :, sd:sd + patch_d, sh:sh + patch_h, sw:sw + patch_w]
                    with _amp_autocast(device_type=self.amp_device, dtype=self.amp_dtype, enabled=self.use_amp):
                        fwd_kw = {"domain_id": domain_id} if self.supports_domain and domain_id is not None else {}
                        outputs = model(patch, return_aux=True, **fwd_kw) if self.supports_aux else model(patch, **fwd_kw)
                        logits = outputs[0] if isinstance(outputs, tuple) else outputs
                    if out is None:
                        out = torch.zeros(
                            (b, logits.shape[1], d, h, w),
                            dtype=logits.dtype,
                            device=accum_device,
                        )
                        count = torch.zeros((b, 1, d, h, w), dtype=logits.dtype, device=accum_device)
                    logits_accum = logits.to(accum_device)
                    out[:, :, sd:sd + patch_d, sh:sh + patch_h, sw:sw + patch_w] += logits_accum
                    count[:, :, sd:sd + patch_d, sh:sh + patch_h, sw:sw + patch_w] += 1

        out = out / count
        if pad_d or pad_h or pad_w:
            out = out[:, :, : d - pad_d, : h - pad_h, : w - pad_w]
        return out.to(self.device)

    def _build_tta_flips(self) -> list[tuple[int, ...]]:
        axes = tuple(self.val_tta_axes)
        if not axes:
            return [()]
        flips = [()]
        for axis in axes:
            flips.append((axis,))
        if len(axes) >= 2:
            for i in range(len(axes)):
                for j in range(i + 1, len(axes)):
                    flips.append((axes[i], axes[j]))
        if len(axes) >= 3:
            flips.append(axes)
        return flips

    def _infer_with_tta(self, images: torch.Tensor, model, domain_id: torch.Tensor | None = None) -> torch.Tensor:
        flips = self._build_tta_flips()
        logits_sum = None
        for axes in flips:
            x = torch.flip(images, dims=axes) if axes else images
            if self.val_use_sliding_window:
                logits = self._sliding_window_inference(x, model, domain_id=domain_id)
            else:
                with _amp_autocast(device_type=self.amp_device, dtype=self.amp_dtype, enabled=self.use_amp):
                    fwd_kw = {"domain_id": domain_id} if self.supports_domain and domain_id is not None else {}
                    outputs = model(x, return_aux=True, **fwd_kw) if self.supports_aux else model(x, **fwd_kw)
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs
            if axes:
                logits = torch.flip(logits, dims=axes)
            logits_sum = logits if logits_sum is None else logits_sum + logits
        return logits_sum / float(len(flips))

    def _log_tensor_stats(self, name, tensor):
        if not torch.is_tensor(tensor):
            self.logger.warning(f"[NaN] {name}: non-tensor ({type(tensor)})")
            return
        finite = torch.isfinite(tensor)
        numel = tensor.numel()
        num_nonfinite = int(numel - finite.sum().item())
        if finite.any():
            finite_vals = tensor[finite]
            min_val = float(finite_vals.min().item())
            max_val = float(finite_vals.max().item())
            mean_val = float(finite_vals.mean().item())
        else:
            min_val = max_val = mean_val = float("nan")
        self.logger.warning(
            f"[NaN] {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
            f"nonfinite={num_nonfinite}/{numel} min={min_val:.6f} "
            f"max={max_val:.6f} mean={mean_val:.6f}"
        )

    def _log_nan_context(self, images, masks, outputs, epoch, batch_idx, stage):
        self.logger.warning(f"[NaN] {stage} epoch={epoch} batch={batch_idx}")
        self._log_tensor_stats("images", images)
        mask, dist_map = self._split_masks(masks)
        self._log_tensor_stats("mask", mask)
        if dist_map is not None:
            self._log_tensor_stats("dist_map", dist_map)
        if isinstance(outputs, tuple):
            main_logits = outputs[0]
            aux_logits = outputs[1:]
            self._log_tensor_stats("logits", main_logits)
            for i, aux in enumerate(aux_logits):
                self._log_tensor_stats(f"aux[{i}]", aux)
        else:
            self._log_tensor_stats("logits", outputs)

    @staticmethod
    def _format_seconds(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _validation_metrics(
        self,
        mean_region_dice: float,
        mean_region_hd95: float,
        mean_loss: float,
        mean_region_dice_per_class: list[float] | np.ndarray | None,
        mean_region_hd95_per_class: list[float] | np.ndarray | None,
    ) -> dict[str, float]:
        metrics = {
            "mean_region_dice": float(mean_region_dice),
            "mean_region_hd95": float(mean_region_hd95),
            "loss": float(mean_loss),
            "mean_loss": float(mean_loss),
            "wt_dice": _resolve_region_metric(mean_region_dice_per_class, 0),
            "tc_dice": _resolve_region_metric(mean_region_dice_per_class, 1),
            "et_dice": _resolve_region_metric(mean_region_dice_per_class, 2),
            "wt_hd95": _resolve_region_metric(mean_region_hd95_per_class, 0),
            "tc_hd95": _resolve_region_metric(mean_region_hd95_per_class, 1),
            "et_hd95": _resolve_region_metric(mean_region_hd95_per_class, 2),
        }
        for idx, region_name in enumerate(self.region_names):
            metrics[_region_metric_key(region_name, "dice")] = _resolve_region_metric(
                mean_region_dice_per_class,
                idx,
            )
            metrics[_region_metric_key(region_name, "hd95")] = _resolve_region_metric(
                mean_region_hd95_per_class,
                idx,
            )
        return metrics

    def _metric_value(self, metric_name: str, metrics: dict[str, float]) -> float:
        return float(metrics.get(metric_name, float("nan")))

    def _repo_root(self) -> Path:
        return Path(__file__).resolve().parents[3]

    def _manifest_artifact_info(self) -> tuple[list[str], str | None]:
        def _candidate_paths(manifest_dir: str | Path | None) -> list[Path]:
            if manifest_dir is None:
                return []
            base = Path(manifest_dir)
            return [base / "train.json", base / "val.json"]

        data_cfg = self.cfg.get("data", {}) if isinstance(self.cfg, dict) else {}
        manifest_paths = _candidate_paths(data_cfg.get("manifest_dir"))

        digest = hashlib.sha1()
        used_paths = []
        for path in sorted({p.resolve() for p in manifest_paths if p.exists()}):
            used_paths.append(str(path))
            digest.update(str(path).encode("utf-8"))
            digest.update(path.read_bytes())
        if not used_paths:
            return [], None
        return used_paths, digest.hexdigest()[:12]

    def _git_commit(self) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(self._repo_root()), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception:
            return None
        commit = result.stdout.strip()
        return commit or None

    def _save_run_artifacts(self) -> None:
        cfg_path = self.exp_dir / "config_resolved.yaml"
        if not cfg_path.exists():
            try:
                with cfg_path.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(self.cfg, f, sort_keys=False, allow_unicode=False)
            except Exception as exc:
                self.logger.warning(f"[Run] Failed to save config_resolved.yaml: {exc}")

        resolved_json_path = self.exp_dir / "resolved_config.json"
        if not resolved_json_path.exists():
            try:
                with resolved_json_path.open("w", encoding="utf-8") as f:
                    json.dump(self.cfg, f, indent=2)
            except Exception as exc:
                self.logger.warning(f"[Run] Failed to save resolved_config.json: {exc}")

        info_path = self.exp_dir / "run_info.json"
        try:
            exp_cfg = self.cfg.get("experiment", {}) if isinstance(self.cfg, dict) else {}
            manifest_paths, manifest_hash = self._manifest_artifact_info()
            params_total = sum(p.numel() for p in self.model.parameters())
            params_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            run_info = {
                "output_dir": str(self.exp_dir),
                "checkpoints_dir": str(self.exp_dir / "checkpoints"),
                "best_model": str(self.exp_dir / "checkpoints" / "best_model.pt"),
                "best_model_ema": str(self.exp_dir / "checkpoints" / "best_model_ema.pt"),
                "best_model_online": str(self.exp_dir / "checkpoints" / "best_model_online.pt"),
                "last_state": str(self.exp_dir / "checkpoints" / "last_state.pt"),
                "config_path": str(exp_cfg.get("config_path", "")),
                "resolved_config_json": str(resolved_json_path),
                "selection_metric": self.selection_metric,
                "selection_mode": self.selection_mode,
                "early_stop_metric": self.early_stop_metric,
                "early_stop_mode": self.early_stop_mode,
                "early_stop_min_epochs": self.early_stop_min_epochs,
                "patience": self.patience,
                "params_total": int(params_total),
                "params_trainable": int(params_trainable),
                "manifest_paths": manifest_paths,
                "manifest_hash": manifest_hash,
                "git_commit": self._git_commit(),
            }
            with info_path.open("w", encoding="utf-8") as f:
                json.dump(run_info, f, indent=2)
        except Exception as exc:
            self.logger.warning(f"[Run] Failed to save run_info.json: {exc}")

    def train_one_epoch(self, epoch):
        self.model.train()
        self.current_epoch = epoch
        total_loss = 0.0
        per_ch_bce = None
        per_ch_dice = None
        per_ch_count = 0

        self.optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(
            self._tqdm_iter(
                self.train_loader,
                desc=f"Training Epoch {epoch}",
                leave=self.tqdm_leave,
                bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
                dynamic_ncols=True,
                mininterval=self.tqdm_mininterval,
                miniters=self.tqdm_miniters if self.tqdm_miniters > 0 else None,
                dynamic_miniters=self.tqdm_dynamic_miniters,
                disable=self.tqdm_disable,
                file=self.tqdm_file,
            ),
            start=1,
        ):
            images, masks = batch[0], batch[1]
            domain_id = batch[2].to(self.device) if len(batch) > 2 else None
            if domain_id is None and self.supports_domain and self.default_domain_id is not None:
                domain_id = torch.full(
                    (images.shape[0],),
                    self.default_domain_id,
                    dtype=torch.long,
                    device=self.device,
                )
            images = images.to(self.device)
            masks = self._to_device(masks)
            _fwd_kw = {"domain_id": domain_id} if self.supports_domain and domain_id is not None else {}
            with _amp_autocast(device_type=self.amp_device, dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(images, return_aux=True, **_fwd_kw) if self.supports_aux else self.model(images, **_fwd_kw)
                main_logits = outputs[0] if isinstance(outputs, tuple) else outputs
                if self._has_nonfinite(main_logits):
                    self._log_nan_context(images, masks, outputs, epoch, batch_idx, "train")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                loss = self._compute_loss(outputs, masks, epoch)
                cons = self._consistency_loss(images, masks, main_logits, epoch)
                if cons is not None:
                    loss = loss + cons
            if not torch.isfinite(loss):
                self._log_nan_context(images, masks, outputs, epoch, batch_idx, "train")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            loss = loss / self.accumulation_steps

            mask, _ = self._split_masks(masks)
            if mask.ndim == 5 and mask.dtype != torch.long:
                main_logits = outputs[0] if isinstance(outputs, tuple) else outputs
                with torch.no_grad():
                    bce = F.binary_cross_entropy_with_logits(
                        main_logits,
                        mask.float(),
                        reduction="none",
                    )
                    bce = bce.mean(dim=(0, 2, 3, 4))
                    prob = torch.sigmoid(main_logits)
                    inter = (prob * mask).sum(dim=(0, 2, 3, 4))
                    union = prob.sum(dim=(0, 2, 3, 4)) + mask.sum(dim=(0, 2, 3, 4))
                    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
                bce_cpu = bce.detach().cpu()
                dice_cpu = dice.detach().cpu()
                if per_ch_bce is None:
                    per_ch_bce = bce_cpu
                    per_ch_dice = dice_cpu
                else:
                    per_ch_bce += bce_cpu
                    per_ch_dice += dice_cpu
                per_ch_count += 1

            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if batch_idx % self.accumulation_steps == 0 or batch_idx == len(self.train_loader):
                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
                if self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self._update_ema()
                self.optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * self.accumulation_steps

        avg_loss = total_loss / max(1, len(self.train_loader))
        self.logger.info(f"Epoch [{epoch}] Train Loss: {avg_loss:.4f}")
        if per_ch_count > 0 and per_ch_bce is not None:
            per_ch_bce = per_ch_bce / per_ch_count
            per_ch_dice = per_ch_dice / per_ch_count
            if len(per_ch_bce) == 3:
                self.logger.info(
                    f"  Train WT/TC/ET BCE: {per_ch_bce[0]:.4f} | {per_ch_bce[1]:.4f} | {per_ch_bce[2]:.4f}"
                )
                self.logger.info(
                    f"  Train WT/TC/ET Dice: {per_ch_dice[0]:.4f} | {per_ch_dice[1]:.4f} | {per_ch_dice[2]:.4f}"
                )
        return avg_loss

    def validate(self, epoch):
        eval_model = self.model
        if (
            self.use_ema
            and self.ema_use_for_eval
            and self.ema_model is not None
            and epoch >= self.ema_start_epoch
        ):
            eval_model = self.ema_model
        eval_model.eval()

        region_dice_scores, region_hd95_scores = [], []
        region_hist = []
        region_hd95_hist = []
        total_loss = 0.0

        with torch.no_grad():
            for batch_idx, batch in enumerate(
                self._tqdm_iter(
                    self.val_loader,
                    desc=f"Validation Epoch {epoch}",
                    leave=self.tqdm_leave,
                    bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
                    mininterval=self.tqdm_mininterval,
                    miniters=self.tqdm_miniters if self.tqdm_miniters > 0 else None,
                    dynamic_miniters=self.tqdm_dynamic_miniters,
                    disable=self.tqdm_disable,
                    file=self.tqdm_file,
                ),
                start=1,
            ):
                images, masks = batch[0], batch[1]
                domain_id = batch[2].to(self.device) if len(batch) > 2 else None
                if domain_id is None and self.supports_domain and self.default_domain_id is not None:
                    domain_id = torch.full(
                        (images.shape[0],),
                        self.default_domain_id,
                        dtype=torch.long,
                        device=self.device,
                    )
                images = images.to(self.device)
                masks = self._to_device(masks)

                if self.val_use_tta:
                    logits = self._infer_with_tta(images, eval_model, domain_id=domain_id)
                    loss = self._compute_loss(logits, masks, epoch)
                    outputs = logits
                elif self.val_use_sliding_window:
                    logits = self._sliding_window_inference(images, eval_model, domain_id=domain_id)
                    loss = self._compute_loss(logits, masks, epoch)
                    outputs = logits
                else:
                    with _amp_autocast(device_type=self.amp_device, dtype=self.amp_dtype, enabled=self.use_amp):
                        fwd_kw = {"domain_id": domain_id} if self.supports_domain and domain_id is not None else {}
                        outputs = eval_model(images, return_aux=True, **fwd_kw) if self.supports_aux else eval_model(images, **fwd_kw)
                        logits = outputs[0] if isinstance(outputs, tuple) else outputs
                        loss = self._compute_loss(outputs, masks, epoch)
                if self._has_nonfinite(logits) or not torch.isfinite(loss):
                    self._log_nan_context(images, masks, outputs, epoch, batch_idx, "val")
                    continue
                total_loss += loss.item()
                logits = logits.float()

                mask, _ = self._split_masks(masks)
                is_multilabel = mask.ndim == 5 and mask.dtype != torch.long

                if is_multilabel:
                    region_metrics = compute_metrics(logits, mask, threshold=self.val_threshold)
                else:
                    pred_cls = torch.argmax(torch.softmax(logits, dim=1), dim=1)
                    tgt_cls = mask

                    def classes_to_regions(cls_mask):
                        wt = ((cls_mask == 1) | (cls_mask == 2) | (cls_mask == 3)).float()
                        tc = ((cls_mask == 1) | (cls_mask == 3)).float()
                        et = (cls_mask == 3).float()
                        return torch.stack([wt, tc, et], dim=1)

                    region_pred = classes_to_regions(pred_cls)
                    region_tgt = classes_to_regions(tgt_cls)
                    region_metrics = compute_metrics(region_pred, region_tgt)

                region_dice_scores.append(region_metrics["Dice"])
                region_hd95_scores.append(region_metrics["HD95"])
                region_hist.append(region_metrics.get("Dice_per_class", []))
                region_hd95_hist.append(region_metrics.get("HD95_per_class", []))

        mean_region_dice = np.nanmean(region_dice_scores)
        mean_region_hd95 = np.nanmean(region_hd95_scores)
        mean_loss = total_loss / max(1, len(self.val_loader))

        mean_region = np.nanmean(np.asarray(region_hist, dtype=float), axis=0) if region_hist else []
        mean_region_hd95_per_class = (
            np.nanmean(np.asarray(region_hd95_hist, dtype=float), axis=0) if region_hd95_hist else []
        )

        self.logger.info(
            f"Epoch [{epoch}] Validation:\n"
            f"  Region Dice(Avg)={mean_region_dice:.4f} | Region HD95={mean_region_hd95:.2f} | Loss={mean_loss:.4f}"
        )
        if len(mean_region) == len(self.region_names):
            for idx, region_name in enumerate(self.region_names):
                self.logger.info(f"     |- {region_name} : {mean_region[idx]:.4f}")

        ckpt_dir = self.exp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = ckpt_dir / f"epoch{epoch:03d}_dice{mean_region_dice:.4f}_loss{mean_loss:.4f}.pt"
        torch.save(self.model.state_dict(), checkpoint_path)

        metrics = self._validation_metrics(
            mean_region_dice=mean_region_dice,
            mean_region_hd95=mean_region_hd95,
            mean_loss=mean_loss,
            mean_region_dice_per_class=mean_region,
            mean_region_hd95_per_class=mean_region_hd95_per_class,
        )
        selection_value = self._metric_value(self.selection_metric, metrics)
        is_best = _metric_improved(selection_value, self.best_selection_value, self.selection_mode)
        if is_best:
            self.best_selection_value = float(selection_value)
            self.best_dice = float(mean_region_dice)
            self.best_loss = float(mean_loss)
            self.best_checkpoint_path = checkpoint_path
            best_copy_path = ckpt_dir / "best_model.pt"
            if self.use_ema and self.ema_model is not None and self.ema_best_from == "ema":
                torch.save(self.ema_model.state_dict(), best_copy_path)
                best_online_path = ckpt_dir / "best_model_online.pt"
                torch.save(self.model.state_dict(), best_online_path)
                self.logger.info("[CKPT] best_model.pt saved from EMA weights.")
            else:
                torch.save(self.model.state_dict(), best_copy_path)
            if self.use_ema and self.ema_model is not None:
                best_ema_path = ckpt_dir / "best_model_ema.pt"
                torch.save(self.ema_model.state_dict(), best_ema_path)
            self.logger.info(
                f"[CKPT] New best model saved: {checkpoint_path.name} "
                f"[{self.selection_metric}={selection_value:.4f}]"
            )

        max_k = 10
        ckpt_files = sorted(
            [f for f in ckpt_dir.glob("*.pt") if f.name != "best_model.pt"],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )
        if len(ckpt_files) > max_k:
            excess = len(ckpt_files) - max_k
            for f in sorted(ckpt_files, key=lambda x: x.stat().st_mtime):
                if excess <= 0:
                    break
                if self.best_checkpoint_path and f == self.best_checkpoint_path:
                    continue
                try:
                    f.unlink()
                    self.logger.info(f"[CKPT] Removed old checkpoint: {f.name}")
                    excess -= 1
                except Exception as e:
                    self.logger.warning(f"[CKPT] Failed to delete {f.name} | {e}")

        metrics["selection_metric"] = selection_value
        return metrics

    def save_training_state(self, epoch: int) -> None:
        ckpt_dir = self.exp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "epoch": int(epoch),
            "model": self.model.state_dict(),
            "cfg": self.cfg,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "best_dice": float(self.best_dice),
            "best_loss": float(self.best_loss),
            "best_selection_value": float(self.best_selection_value),
            "selection_metric": self.selection_metric,
            "selection_mode": self.selection_mode,
            "early_stop_metric": self.early_stop_metric,
            "early_stop_mode": self.early_stop_mode,
            "early_stop_min_epochs": int(self.early_stop_min_epochs),
            "patience": int(self.patience),
            "early_best_value": float(self.early_best_value),
            "early_best_loss": float(self.early_best_loss),
            "early_wait": int(self.early_wait),
        }
        if self.use_ema and self.ema_model is not None:
            state["ema"] = self.ema_model.state_dict()
            state["ema_num_updates"] = int(self.ema_num_updates)
        torch.save(state, ckpt_dir / "last_state.pt")
        torch.save(state, ckpt_dir / "last.pth")

    def load_checkpoint(self, path: str) -> None:
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            self.logger.error(f"[Resume] Checkpoint not found: {ckpt_path}. Training from scratch.")
            return
        self.logger.info(f"[Resume] Loading checkpoint: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        if "model" in state:
            self.model.load_state_dict(state["model"])
            self.logger.info("[Resume] Model weights restored.")
        else:
            self.model.load_state_dict(state)
            self.logger.info("[Resume] Loaded bare model state_dict (no optimizer state).")
            return

        if "optimizer" in state and state["optimizer"] is not None:
            try:
                self.optimizer.load_state_dict(state["optimizer"])
                self.logger.info("[Resume] Optimizer state restored.")
            except Exception as exc:
                self.logger.warning(f"[Resume] Could not restore optimizer state: {exc}")

        if self.scheduler and "scheduler" in state and state["scheduler"] is not None:
            try:
                self.scheduler.load_state_dict(state["scheduler"])
                self.logger.info("[Resume] Scheduler state restored.")
            except Exception as exc:
                self.logger.warning(f"[Resume] Could not restore scheduler state: {exc}")

        if "scaler" in state and state["scaler"] is not None:
            try:
                self.scaler.load_state_dict(state["scaler"])
                self.logger.info("[Resume] GradScaler state restored.")
            except Exception as exc:
                self.logger.warning(f"[Resume] Could not restore scaler state: {exc}")

        if self.use_ema and self.ema_model is not None and "ema" in state:
            try:
                self.ema_model.load_state_dict(state["ema"])
                self.ema_num_updates = int(state.get("ema_num_updates", 0))
                self.logger.info("[Resume] EMA model state restored.")
            except Exception as exc:
                self.logger.warning(f"[Resume] Could not restore EMA state: {exc}")

        self.best_dice = float(state.get("best_dice", 0.0))
        self.best_loss = float(state.get("best_loss", float("inf")))
        self.best_selection_value = float(
            state.get("best_selection_value", state.get("best_dice", self.best_selection_value))
        )
        loaded_selection_metric = str(state.get("selection_metric", self.selection_metric))
        loaded_selection_mode = str(state.get("selection_mode", self.selection_mode))
        loaded_early_stop_metric = str(state.get("early_stop_metric", self.early_stop_metric))
        loaded_early_stop_mode = str(state.get("early_stop_mode", self.early_stop_mode))
        self.selection_metric = loaded_selection_metric
        self.selection_mode = loaded_selection_mode
        self.early_stop_metric = loaded_early_stop_metric
        self.early_stop_mode = loaded_early_stop_mode
        self.early_stop_min_epochs = int(
            state.get("early_stop_min_epochs", self.early_stop_min_epochs)
        )
        self.patience = int(state.get("patience", self.patience))
        self.early_best_value = float(
            state.get("early_best_value", state.get("early_best_loss", self.early_best_value))
        )
        self.early_best_loss = float(state.get("early_best_loss", float("inf")))
        self.early_wait = int(state.get("early_wait", 0))
        self._resume_epoch = int(state.get("epoch", 0))
        if self.resume_override_metrics:
            self.logger.info("[Resume] Overriding resumed selection/early-stop metrics from config.")
            current_selection_metric = _normalize_metric_name(
                self.cfg.get("train", {}).get("selection_metric"),
                default="mean_region_dice",
            )
            current_selection_mode = _metric_mode(
                current_selection_metric,
                explicit_mode=self.cfg.get("train", {}).get("selection_mode"),
            )
            current_early_metric = _normalize_metric_name(
                self.cfg.get("train", {}).get("early_stop_metric"),
                default="loss",
            )
            current_early_mode = _metric_mode(
                current_early_metric,
                explicit_mode=self.cfg.get("train", {}).get("early_stop_mode"),
            )
            self.selection_metric = current_selection_metric
            self.selection_mode = current_selection_mode
            self.early_stop_metric = current_early_metric
            self.early_stop_mode = current_early_mode
            self.early_stop_min_epochs = max(
                1,
                int(self.cfg.get("train", {}).get("early_stop_min_epochs", self.early_stop_min_epochs)),
            )
            self.patience = int(self.cfg.get("train", {}).get("patience", self.patience))
            self.best_selection_value = (
                float(self.best_dice)
                if self.selection_metric == "mean_region_dice"
                else _initial_metric_best(self.selection_mode)
            )
            self.early_best_value = (
                float(self.best_dice)
                if self.early_stop_metric == "mean_region_dice"
                else _initial_metric_best(self.early_stop_mode)
            )
            self.early_wait = 0
        self.logger.info(
            f"[Resume] Restored: epoch={self._resume_epoch}, best_dice={self.best_dice:.4f}"
        )

    def fit(self, epochs=None, start_epoch=None):
        epochs = epochs or self.cfg["epochs"]
        if start_epoch is None:
            start_epoch = self._resume_epoch + 1 if self._resume_epoch > 0 else 1
        start_epoch = max(1, int(start_epoch))
        if start_epoch > epochs:
            self.logger.info(
                f"Start epoch {start_epoch} exceeds total epochs {epochs}. Nothing to train."
            )
            return
        self.logger.info(f"Start training for {epochs} epochs (from epoch {start_epoch})...")

        epoch_times = []

        interrupted = False
        try:
            for epoch in range(start_epoch, epochs + 1):
                epoch_start = time.perf_counter()
                train_start = time.perf_counter()
                self._apply_sinkhorn_temperature(epoch)
                self._apply_lr_rewarm(epoch)
                train_loss = self.train_one_epoch(epoch)
                train_time = time.perf_counter() - train_start
                val_interval = self._get_val_interval(epoch)
                do_val = (epoch % val_interval == 0) or (epoch == epochs)
                if do_val:
                    val_start = time.perf_counter()
                    val_metrics = self.validate(epoch)
                    mean_dice = float(val_metrics.get("mean_region_dice", float("nan")))
                    mean_loss = float(val_metrics.get("mean_loss", float("nan")))
                    val_time = time.perf_counter() - val_start
                else:
                    val_metrics = None
                    mean_dice, mean_loss = None, None
                    val_time = 0.0
                    self.logger.info(f"Epoch [{epoch}] Skipping validation (interval {val_interval}).")

                if self.scheduler:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        if mean_loss is not None:
                            self.scheduler.step(mean_loss)
                    else:
                        self.scheduler.step()
                    try:
                        current_lr = self.scheduler.get_last_lr()[0]
                        self.logger.info(f"Next Learning Rate: {current_lr:.6f}")
                    except Exception:
                        self.logger.warning("Failed to read scheduler learning rate.")

                self.logger.info(f"Epoch [{epoch}] Finished.")
                epoch_time = time.perf_counter() - epoch_start
                epoch_times.append(epoch_time)
                avg_epoch = sum(epoch_times) / len(epoch_times)
                eta_seconds = avg_epoch * max(0, epochs - epoch)
                self.logger.info(
                    "Epoch [%d] Time: train %.1fs | val %.1fs | total %.1fs | eta %s",
                    epoch,
                    train_time,
                    val_time,
                    epoch_time,
                    self._format_seconds(eta_seconds),
                )

                if val_metrics is not None:
                    early_value = self._metric_value(self.early_stop_metric, val_metrics)
                    if _metric_improved(early_value, self.early_best_value, self.early_stop_mode):
                        self.early_best_value = float(early_value)
                        if np.isfinite(mean_loss):
                            self.early_best_loss = float(mean_loss)
                        self.early_wait = 0
                        self.logger.info(
                            f"[BEST] Improved Validation {self.early_stop_metric} "
                            f"-> {early_value:.4f}"
                        )
                    else:
                        self.early_wait += 1
                        self.logger.info(
                            f"No improvement in {self.early_stop_metric} "
                            f"({self.early_wait}/{self.patience} patience)"
                        )
                        if epoch < self.early_stop_min_epochs:
                            self.logger.info(
                                f"[STOP] Early stopping armed at epoch >= {self.early_stop_min_epochs}; "
                                f"current epoch={epoch}."
                            )
                        elif _can_stop_early(
                            epoch,
                            self.early_stop_min_epochs,
                            self.early_wait,
                            self.patience,
                        ):
                            self.logger.info(
                                f"[STOP] Early stopping triggered after {self.patience} epochs"
                            )
                            self.save_training_state(epoch)
                            break
                else:
                    self.logger.info("Validation skipped; early stopping not updated.")
                self.save_training_state(epoch)
        except KeyboardInterrupt:
            interrupted = True
            self.logger.info("[STOP] KeyboardInterrupt received; stopping training.")
        finally:
            if self.report_model_stats:
                tag = "interrupt" if interrupted else "end"
                self._log_model_stats(tag)

        if not interrupted:
            self.logger.info(
                f"Training complete. Best {self.early_stop_metric}: {self.early_best_value:.4f}"
            )
