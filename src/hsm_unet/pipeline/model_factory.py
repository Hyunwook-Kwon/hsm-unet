from __future__ import annotations

import torch.nn as nn

from hsm_unet.models.architectures.hsm_unet import HSMUNet


def build_hsm_unet(model_cfg: dict) -> nn.Module:
    return HSMUNet(
        in_ch=model_cfg.get("in_channels", 4),
        out_ch=model_cfg.get("out_channels", 3),
        base_dim=model_cfg.get("base_dim", 16),
        deep_supervision=bool(model_cfg.get("deep_supervision", True)),
        max_groups=int(model_cfg.get("max_groups", 8)),
        depth=int(model_cfg.get("depth", 3)),
        window_size=model_cfg.get("window_size", 16),
        mamba_d_state=model_cfg.get("mamba_d_state", 16),
        mamba_d_conv=model_cfg.get("mamba_d_conv", 4),
        mamba_expand=model_cfg.get("mamba_expand", 2),
        mamba_curve=model_cfg.get("mamba_curve", model_cfg.get("serialization_curve", "hilbert")),
        use_hsm=bool(model_cfg.get("use_hsm", True)),
        use_mamba_bottleneck=bool(model_cfg.get("use_mamba_bottleneck", True)),
        use_glu=bool(model_cfg.get("use_glu", True)),
        use_sinkhorn=bool(model_cfg.get("use_sinkhorn", True)),
        use_hsm_mamba=bool(model_cfg.get("use_hsm_mamba", True)),
        serialization_curve=model_cfg.get("serialization_curve", "hilbert"),
        num_bottleneck_blocks=int(model_cfg.get("num_bottleneck_blocks", 1)),
        use_dataset_aware_head=bool(model_cfg.get("use_dataset_aware_head", False)),
        num_datasets=int(model_cfg.get("num_datasets", 2)),
        use_domain_token=bool(model_cfg.get("use_domain_token", False)),
        use_hsm_multiscale=bool(model_cfg.get("use_hsm_multiscale", False)),
        pool_kernels=model_cfg.get("pool_kernels"),
    )
