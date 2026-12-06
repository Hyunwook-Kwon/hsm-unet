import torch
import torch.nn as nn

from ..blocks.base_blocks import ConvBlock3DGN, LightweightUp3D
from ..blocks.hsm_encoder_block import HSMEncoderBlock
from ..blocks.mamba_bottleneck_block import MambaBottleneckBlock
from ..blocks.hilbert_utils import cached_sort_idx_device
from ..blocks.domain_token import DomainConditioningToken


class HSMUNet(nn.Module):
    def __init__(
        self,
        in_ch=4,
        out_ch=3,
        base_dim=16,
        window_size=16,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        mamba_curve: str = "hilbert",
        deep_supervision: bool = True,
        max_groups: int = 8,
        use_hsm: bool = True,
        use_mamba_bottleneck: bool = True,
        use_glu: bool = True,
        use_sinkhorn: bool = True,
        use_hsm_mamba: bool = True,
        serialization_curve: str = "hilbert",
        depth: int = 3,
        num_bottleneck_blocks: int = 1,
        use_dataset_aware_head: bool = False,
        num_datasets: int = 2,
        use_domain_token: bool = False,
        use_hsm_multiscale: bool = False,
        pool_kernels=None,
    ):
        super().__init__()
        self.use_dataset_aware_head = bool(use_dataset_aware_head)
        self.num_datasets = max(1, int(num_datasets))
        self.use_domain_token = bool(use_domain_token)
        self.deep_supervision = bool(deep_supervision)
        self.use_hsm = bool(use_hsm)
        self.use_hsm_multiscale = self.use_hsm and bool(use_hsm_multiscale)
        self.use_mamba_bottleneck = bool(use_mamba_bottleneck)
        self.use_sinkhorn = bool(use_sinkhorn)
        self.use_hsm_mamba = bool(use_hsm_mamba)
        self.serialization_curve = str(serialization_curve).lower()
        self.mamba_curve = str(mamba_curve).lower()
        self.depth = int(depth)
        requested_bottleneck_blocks = int(num_bottleneck_blocks)
        if self.use_mamba_bottleneck and requested_bottleneck_blocks < 1:
            raise ValueError(
                "num_bottleneck_blocks must be >= 1 when use_mamba_bottleneck is true"
            )
        self.num_bottleneck_blocks = max(0, requested_bottleneck_blocks)

        if self.serialization_curve not in ("hilbert", "morton", "raster"):
            raise ValueError("serialization_curve must be one of: hilbert, morton, raster")
        if self.mamba_curve not in ("hilbert", "morton", "raster"):
            raise ValueError("mamba_curve must be one of: hilbert, morton, raster")
        if self.depth not in (3, 4):
            raise ValueError("depth must be 3 or 4")
        pool_kernels = [
            tuple(int(v) for v in k) if isinstance(k, (list, tuple)) else (int(k),) * 3
            for k in (pool_kernels or [2] * self.depth)
        ]
        if len(pool_kernels) != self.depth:
            raise ValueError("pool_kernels must list one kernel per encoder stage")
        self.pool_kernels = pool_kernels

        common_mamba_kw = dict(
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            max_groups=max_groups,
            use_glu=use_glu,
        )
        hsm_kw = dict(
            **common_mamba_kw,
            use_sinkhorn=use_sinkhorn,
            use_hsm_mamba=use_hsm_mamba,
        )

        self.enc1 = ConvBlock3DGN(in_ch, base_dim, max_groups=max_groups)
        self.pool1 = nn.MaxPool3d(pool_kernels[0])
        self.enc2 = ConvBlock3DGN(base_dim, base_dim * 2, max_groups=max_groups)

        if self.use_hsm_multiscale:
            self.mamba2 = HSMEncoderBlock(
                base_dim * 2,
                window_size=max(window_size // 2, 4),
                **hsm_kw,
            )
        else:
            self.mamba2 = None

        self.pool2 = nn.MaxPool3d(pool_kernels[1])
        self.enc3 = ConvBlock3DGN(base_dim * 2, base_dim * 4, max_groups=max_groups)

        if self.use_hsm:
            self.mamba3 = HSMEncoderBlock(
                base_dim * 4,
                window_size=window_size,
                **hsm_kw,
            )
        else:
            self.mamba3 = None
        self.pool3 = nn.MaxPool3d(pool_kernels[2])

        if self.depth == 4:
            self.enc4 = ConvBlock3DGN(base_dim * 4, base_dim * 8, max_groups=max_groups)
            self.pool4 = nn.MaxPool3d(pool_kernels[3])
            _bn_in = base_dim * 8
            _bn_out = base_dim * 16
        else:
            self.enc4 = None
            self.pool4 = None
            _bn_in = base_dim * 4
            _bn_out = base_dim * 8

        if self.use_domain_token:
            self.domain_token_enc3 = DomainConditioningToken(base_dim * 4, num_datasets)
            self.domain_token_bn = DomainConditioningToken(_bn_out, num_datasets)
        else:
            self.domain_token_enc3 = None
            self.domain_token_bn = None

        self.bottleneck = ConvBlock3DGN(_bn_in, _bn_out, max_groups=max_groups)

        if self.use_mamba_bottleneck:
            self.mamba_bottleneck = nn.ModuleList([
                MambaBottleneckBlock(
                    _bn_out,
                    curve=self.mamba_curve,
                    **common_mamba_kw,
                )
                for _ in range(self.num_bottleneck_blocks)
            ])
        else:
            self.mamba_bottleneck = nn.ModuleList()

        if self.depth == 4:
            self.up3 = LightweightUp3D(_bn_out, base_dim * 8, scale_factor=pool_kernels[3])
            self.dec3 = ConvBlock3DGN(base_dim * 16, base_dim * 8, max_groups=max_groups)
            self.up2 = LightweightUp3D(base_dim * 8, base_dim * 4, scale_factor=pool_kernels[2])
            self.dec2 = ConvBlock3DGN(base_dim * 8,  base_dim * 4, max_groups=max_groups)
            self.up1 = LightweightUp3D(base_dim * 4, base_dim * 2, scale_factor=pool_kernels[1])
            self.dec1 = ConvBlock3DGN(base_dim * 4,  base_dim * 2, max_groups=max_groups)
            self.up0 = LightweightUp3D(base_dim * 2, base_dim, scale_factor=pool_kernels[0])
            self.dec0 = ConvBlock3DGN(base_dim * 2,  base_dim,     max_groups=max_groups)
        else:
            self.up3  = None
            self.dec3 = None
            self.up2 = LightweightUp3D(_bn_out,      base_dim * 4, scale_factor=pool_kernels[2])
            self.dec2 = ConvBlock3DGN(base_dim * 8,  base_dim * 4, max_groups=max_groups)
            self.up1 = LightweightUp3D(base_dim * 4, base_dim * 2, scale_factor=pool_kernels[1])
            self.dec1 = ConvBlock3DGN(base_dim * 4,  base_dim * 2, max_groups=max_groups)
            self.up0 = LightweightUp3D(base_dim * 2, base_dim, scale_factor=pool_kernels[0])
            self.dec0 = ConvBlock3DGN(base_dim * 2,  base_dim,     max_groups=max_groups)

        if self.use_dataset_aware_head:
            self.final = nn.ModuleList(
                [nn.Conv3d(base_dim, out_ch, kernel_size=1) for _ in range(self.num_datasets)]
            )
            if self.deep_supervision:
                self.aux1 = nn.ModuleList(
                    [nn.Conv3d(base_dim * 2, out_ch, kernel_size=1) for _ in range(self.num_datasets)]
                )
                self.aux2 = nn.ModuleList(
                    [nn.Conv3d(base_dim * 4, out_ch, kernel_size=1) for _ in range(self.num_datasets)]
                )
        else:
            self.final = nn.Conv3d(base_dim, out_ch, kernel_size=1)
            if self.deep_supervision:
                self.aux1 = nn.Conv3d(base_dim * 2, out_ch, kernel_size=1)
                self.aux2 = nn.Conv3d(base_dim * 4, out_ch, kernel_size=1)

    def _get_curve_indices(self, d, h, w, device, curve: str):
        return cached_sort_idx_device(d, h, w, curve=curve, device=str(device))

    def _apply_head(self, head, features, domain_id):
        if not self.use_dataset_aware_head:
            return head(features)
        if domain_id is None:
            return head[0](features)
        unique = domain_id.unique()
        if unique.numel() == 1:
            return head[int(unique.item())](features)
        parts = []
        for i in range(features.shape[0]):
            did = int(domain_id[i].item())
            parts.append(head[did](features[i:i+1]))
        return torch.cat(parts, dim=0)

    def forward(self, x, hilbert_indices_list=None, return_aux: bool = False, domain_id=None):
        d, h, w = x.shape[-3:]
        divisor = 16 if self.depth == 4 else 8
        if d % divisor != 0 or h % divisor != 0 or w % divisor != 0:
            raise ValueError(
                f"Input D/H/W must each be divisible by {divisor} (depth={self.depth})."
            )

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        if self.mamba2 is not None:
            h2_idx = self._get_curve_indices(
                *e2.shape[-3:], e2.device, curve=self.serialization_curve
            )
            e2 = self.mamba2(e2, h2_idx)
        e3 = self.enc3(self.pool2(e2))

        if self.mamba3 is not None:
            h3_idx = (
                hilbert_indices_list[0]
                if hilbert_indices_list and len(hilbert_indices_list) > 0
                else self._get_curve_indices(
                    *e3.shape[-3:], e3.device, curve=self.serialization_curve
                )
            )
            e3 = self.mamba3(e3, h3_idx)
        if self.domain_token_enc3 is not None:
            e3 = self.domain_token_enc3(e3, domain_id)

        if self.depth == 4:
            e4 = self.enc4(self.pool3(e3))
            b  = self.bottleneck(self.pool4(e4))
        else:
            b = self.bottleneck(self.pool3(e3))

        if self.mamba_bottleneck:
            hb_idx = (
                hilbert_indices_list[1]
                if hilbert_indices_list and len(hilbert_indices_list) > 1
                else self._get_curve_indices(
                    *b.shape[-3:], b.device, curve=self.mamba_curve
                )
            )
            for mamba_blk in self.mamba_bottleneck:
                b = mamba_blk(b, hb_idx)
        if self.domain_token_bn is not None:
            b = self.domain_token_bn(b, domain_id)

        if self.depth == 4:
            d3 = self.dec3(torch.cat([self.up3(b),  e4], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e3], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e2], dim=1))
            d0 = self.dec0(torch.cat([self.up0(d1), e1], dim=1))
        else:
            d2 = self.dec2(torch.cat([self.up2(b),  e3], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e2], dim=1))
            d0 = self.dec0(torch.cat([self.up0(d1), e1], dim=1))

        main_logits = self._apply_head(self.final, d0, domain_id)

        if self.deep_supervision and return_aux:
            return main_logits, self._apply_head(self.aux1, d1, domain_id), self._apply_head(self.aux2, d2, domain_id)
        return main_logits
