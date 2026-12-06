from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

from hsm_unet.pipeline.common import (
    check_divisible_by_8,
    parse_epoch_from_name,
    parse_target_size,
    random_subset,
    resolve_resume_checkpoint,
    resolve_num_workers,
    scan_best_dice,
    set_cosine_lr,
)
from hsm_unet.config import load_resolved_config
from hsm_unet.pipeline.builders import build_train_val_datasets
from hsm_unet.pipeline.model_factory import build_hsm_unet
from hsm_unet.train.trainer import Trainer
from hsm_unet.utils.seed import set_seed


def _optimizer_group_sizes_from_state(opt_state: dict) -> list[int]:
    groups = opt_state.get("param_groups", [])
    sizes = []
    for group in groups:
        params = group.get("params", [])
        sizes.append(len(params))
    return sizes


def _optimizer_group_sizes_from_optimizer(optimizer: torch.optim.Optimizer) -> list[int]:
    sizes = []
    for group in optimizer.param_groups:
        params = group.get("params", [])
        sizes.append(len(params))
    return sizes


def _optimizer_state_compatible(
    optimizer: torch.optim.Optimizer, opt_state: dict
) -> tuple[bool, str]:
    loaded_sizes = _optimizer_group_sizes_from_state(opt_state)
    current_sizes = _optimizer_group_sizes_from_optimizer(optimizer)
    if len(loaded_sizes) != len(current_sizes):
        return (
            False,
            f"optimizer group count mismatch (ckpt={len(loaded_sizes)}, current={len(current_sizes)})",
        )
    for idx, (loaded, current) in enumerate(zip(loaded_sizes, current_sizes)):
        if loaded != current:
            return (
                False,
                f"optimizer group[{idx}] param count mismatch (ckpt={loaded}, current={current})",
            )
    return True, ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the 3D HSM-UNet.")
    parser.add_argument("--config", required=True, help="Path to a configs/3d/*.yaml file.")
    parser.add_argument(
        "--root-base",
        default=None,
        help="Preprocessed .npz root (overrides data.root_base in the config).",
    )
    parser.add_argument("--target-size", default=None, help="Spatial size H,W,D override.")
    parser.add_argument("--crop-size", default=None, help="Spatial size H,W,D override.")
    parser.add_argument("--use-dist-map", action="store_true", help="Use dist_map from npz.")
    parser.add_argument("--subset-ratio", type=float, default=None, help="Subset ratio (0<r<=1).")
    parser.add_argument("--resume", default="", help="Checkpoint path or 'auto'.")
    parser.add_argument(
        "--resume-epoch",
        type=int,
        default=None,
        help="Epoch override for weight-only checkpoint resume.",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers override.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Experiment seed override.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Experiment output directory override; use a unique directory for each seed.",
    )
    parser.add_argument(
        "--manifest-dir",
        default=None,
        help="Split manifest directory (overrides data.manifest_dir in the config).",
    )
    parser.add_argument(
        "--dataset-type",
        default=None,
        help="Dataset profile name (overrides data.dataset_type in config).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[3]

    cfg = load_resolved_config(args.config)
    cfg.setdefault("experiment", {})["config_path"] = str(Path(args.config).resolve())
    exp_cfg = cfg.setdefault("experiment", {})
    if args.seed is not None:
        exp_cfg["seed"] = int(args.seed)
    if args.output_dir:
        exp_cfg["output_dir"] = str(args.output_dir)
    set_seed(int(exp_cfg["seed"]))
    if args.dataset_type:
        cfg.setdefault("data", {})["dataset_type"] = args.dataset_type
    if args.manifest_dir:
        cfg.setdefault("data", {})["manifest_dir"] = str(args.manifest_dir)

    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    exp_cfg = cfg.get("experiment", {})

    cfg_target = data_cfg.get("target_size")
    cfg_crop = data_cfg.get("crop_size")

    shared_crop_raw = args.crop_size or cfg_crop

    train_crop_raw = data_cfg.get("train_crop_size", shared_crop_raw)
    val_crop_raw = val_cfg.get("crop_size", shared_crop_raw)

    def _parse_size(raw):
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            return tuple(int(v) for v in raw)
        return parse_target_size(str(raw))

    train_crop_size = _parse_size(train_crop_raw)
    val_crop_size = _parse_size(val_crop_raw)

    if train_crop_size is not None:
        check_divisible_by_8(train_crop_size)
    if val_crop_size is not None:
        check_divisible_by_8(val_crop_size)

    target_raw = args.target_size or cfg_target or "128,128,128"
    if isinstance(target_raw, (list, tuple)):
        target_size = tuple(int(v) for v in target_raw)
    else:
        target_size = parse_target_size(str(target_raw))
    check_divisible_by_8(target_size)

    root_base = str(args.root_base or data_cfg.get("root_base") or "data/preprocessed")

    use_dist_map = bool(data_cfg.get("use_dist_map", False)) or args.use_dist_map
    train_full, val_full = build_train_val_datasets(
        cfg=cfg,
        root_base=root_base,
        target_size=target_size,
        train_crop_size=train_crop_size,
        val_crop_size=val_crop_size,
        use_dist_map=use_dist_map,
    )

    cfg_ratio = float(data_cfg.get("subset_ratio", 1.0))
    subset_ratio = cfg_ratio if args.subset_ratio is None else args.subset_ratio
    val_subset_ratio = float(val_cfg.get("subset_ratio", subset_ratio))
    seed = int(exp_cfg["seed"])
    train_ds = random_subset(train_full, subset_ratio, seed)
    val_ds = random_subset(val_full, val_subset_ratio, seed + 1)
    print(f"[HSM_UNet] Train: {len(train_ds)} | Val: {len(val_ds)}")

    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg.get("num_workers", 0))
    num_workers, shm_warn = resolve_num_workers(num_workers)
    if shm_warn:
        print(shm_warn)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size if args.batch_size is not None else int(cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_hsm_unet(cfg.get("model", {}))
    model_cfg = cfg.get("model", {})
    bottleneck_curve = str(
        model_cfg.get("mamba_curve", model_cfg.get("serialization_curve", "hilbert"))
    )
    print(
        "[HSM_UNet] "
        f"base_dim={int(model_cfg.get('base_dim', 16))} "
        f"depth={int(model_cfg.get('depth', 3))} "
        f"bottleneck_blocks={int(model_cfg.get('num_bottleneck_blocks', 1))} "
        f"encoder_curve={str(model_cfg.get('serialization_curve', 'hilbert'))} "
        f"bottleneck_curve={bottleneck_curve} "
        f"use_hsm={bool(model_cfg.get('use_hsm', True))} "
        f"use_sinkhorn={bool(model_cfg.get('use_sinkhorn', True))} "
        f"use_hsm_mamba={bool(model_cfg.get('use_hsm_mamba', True))} "
        f"use_bottleneck_mamba={bool(model_cfg.get('use_mamba_bottleneck', True))} "
        f"use_glu={bool(model_cfg.get('use_glu', True))} "
        f"deep_supervision={bool(model_cfg.get('deep_supervision', True))}"
    )
    if hasattr(model, "mamba_bottleneck") and len(getattr(model, "mamba_bottleneck", [])) > 0:
        mamba_impl = type(model.mamba_bottleneck[0].mamba).__module__
        print(f"[HSM_UNet] mamba_impl={mamba_impl}")
    print(f"[HSMUNet] Params: {sum(p.numel() for p in model.parameters())}")

    compile_cfg = cfg.get("compile", {})
    if bool(compile_cfg.get("enabled", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    device = str(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")).strip().lower()
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "HSM-UNet training requires CUDA in this repository. "
            "The current model path uses mamba_ssm/causal_conv1d kernels, which are CUDA-only "
            "and assert x.is_cuda() inside the HSM encoder / Mamba bottleneck. "
            f"Requested device='{device}', torch.cuda.is_available()={torch.cuda.is_available()}."
        )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 1e-5)))
    scheduler = None
    sched_cfg = cfg.get("scheduler", {})
    sched_type = str(sched_cfg.get("type", "")).lower()
    if sched_type == "cosineannealinglr":
        t_max = int(sched_cfg.get("T_max", cfg.get("epochs", 1)))
        eta_min = float(sched_cfg.get("eta_min", 0.0))
        scheduler = CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
    elif sched_type in ("cosine_warm_restarts", "cosineannealingwarmrestarts", "warm_restarts"):
        t0 = int(sched_cfg.get("T_0", sched_cfg.get("t0", 10)))
        t_mult = int(sched_cfg.get("T_mult", sched_cfg.get("t_mult", 1)))
        eta_min = float(sched_cfg.get("eta_min", 0.0))
        warmup_epochs = int(sched_cfg.get("warmup_epochs", 0))
        warmup_factor = float(sched_cfg.get("warmup_start_factor", 0.1))
        cosine = CosineAnnealingWarmRestarts(optimizer, T_0=t0, T_mult=t_mult, eta_min=eta_min)
        if warmup_epochs > 0:
            warmup = LinearLR(optimizer, start_factor=warmup_factor, total_iters=warmup_epochs)
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = cosine

    trainer = Trainer(cfg, model, train_loader, val_loader, optimizer, scheduler=scheduler)
    start_epoch = 1
    resume_value = args.resume
    if not resume_value:
        resume_cfg = exp_cfg.get("resume", "")
        if resume_cfg:
            resume_value = str(resume_cfg)
        elif bool(exp_cfg.get("auto_resume", False)):
            resume_value = "auto"

    if resume_value:
        exp_dir = trainer.exp_dir
        if not args.resume:
            print(f"[Resume] Using resume setting from config: {resume_value}")
        ckpt_path = resolve_resume_checkpoint(repo_root, resume_value, exp_dir)
        if ckpt_path is None:
            print(f"[Resume] Checkpoint not found for '{resume_value}'.")
        else:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model" in state:
                model.load_state_dict(state["model"], strict=False)
                optimizer_restored = False
                if "optimizer" in state and state["optimizer"]:
                    ok, reason = _optimizer_state_compatible(optimizer, state["optimizer"])
                    if ok:
                        try:
                            optimizer.load_state_dict(state["optimizer"])
                            optimizer_restored = True
                        except Exception as exc:
                            print(f"[Resume] Failed to restore optimizer state: {exc}")
                    else:
                        print(
                            "[Resume] Optimizer state incompatible with current model; "
                            f"skipping optimizer restore ({reason})."
                        )
                        print(
                            "[Resume] Continuing with model weights only. "
                            "This is expected after architecture/refactor changes."
                        )
                if scheduler is not None and state.get("scheduler"):
                    if optimizer_restored:
                        try:
                            scheduler.load_state_dict(state["scheduler"])
                        except Exception as exc:
                            print(f"[Resume] Failed to restore scheduler state: {exc}")
                    else:
                        print("[Resume] Scheduler state skipped because optimizer was not restored.")
                if state.get("scaler"):
                    try:
                        trainer.scaler.load_state_dict(state["scaler"])
                    except Exception as exc:
                        print(f"[Resume] Failed to restore GradScaler state: {exc}")
                if state.get("ema") and getattr(trainer, "use_ema", False) and trainer.ema_model is not None:
                    try:
                        trainer.ema_model.load_state_dict(state["ema"])
                        trainer.ema_num_updates = int(state.get("ema_num_updates", trainer.ema_num_updates))
                    except Exception as exc:
                        print(f"[Resume] Failed to restore EMA state: {exc}")
                trainer.best_dice = float(state.get("best_dice", trainer.best_dice))
                trainer.best_loss = float(state.get("best_loss", trainer.best_loss))
                trainer.best_selection_value = float(
                    state.get("best_selection_value", state.get("best_dice", trainer.best_selection_value))
                )
                trainer.selection_metric = str(state.get("selection_metric", trainer.selection_metric))
                trainer.selection_mode = str(state.get("selection_mode", trainer.selection_mode))
                trainer.early_stop_metric = str(
                    state.get("early_stop_metric", trainer.early_stop_metric)
                )
                trainer.early_stop_mode = str(state.get("early_stop_mode", trainer.early_stop_mode))
                trainer.early_stop_min_epochs = int(
                    state.get("early_stop_min_epochs", trainer.early_stop_min_epochs)
                )
                trainer.patience = int(state.get("patience", trainer.patience))
                trainer.early_best_value = float(
                    state.get("early_best_value", state.get("early_best_loss", trainer.early_best_value))
                )
                trainer.early_best_loss = float(state.get("early_best_loss", trainer.early_best_loss))
                trainer.early_wait = int(state.get("early_wait", trainer.early_wait))
                last_epoch = int(state.get("epoch", 0))
                start_epoch = max(1, last_epoch + 1)
                print(f"[Resume] Loaded full state from {ckpt_path} (epoch {last_epoch}).")
            else:
                model.load_state_dict(state, strict=False)
                if getattr(trainer, "use_ema", False) and trainer.ema_model is not None:
                    trainer.ema_model.load_state_dict(model.state_dict())
                    trainer.ema_num_updates = 0
                    print("[Resume] EMA initialized from model weights.")
                last_epoch = args.resume_epoch if args.resume_epoch is not None else (parse_epoch_from_name(ckpt_path) or 0)
                start_epoch = max(1, last_epoch + 1)
                print(f"[Resume] Loaded model weights from {ckpt_path} (epoch {last_epoch}).")
                if scheduler is not None and isinstance(scheduler, CosineAnnealingLR):
                    t_max = int(sched_cfg.get("T_max", cfg.get("epochs", 1)))
                    eta_min = float(sched_cfg.get("eta_min", 0.0))
                    lr = set_cosine_lr(optimizer, float(cfg["lr"]), eta_min, t_max, last_epoch)
                    scheduler.last_epoch = last_epoch
                    print(f"[Resume] Cosine LR set to {lr:.6f} at epoch {last_epoch}.")
                elif scheduler is not None:
                    print("[Resume] Scheduler state not restored (weights-only checkpoint).")
                best_dice = scan_best_dice(exp_dir / "checkpoints")
                if best_dice is not None:
                    trainer.best_dice = max(trainer.best_dice, float(best_dice))

    total_epochs = int(cfg.get("epochs", 1))
    if start_epoch > total_epochs:
        print(f"[Resume] start_epoch={start_epoch} exceeds total_epochs={total_epochs}.")
        return
    trainer.fit(epochs=total_epochs, start_epoch=start_epoch)
