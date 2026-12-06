import torch
import torch.nn as nn
import warnings

from mamba_ssm import Mamba2

from .base_blocks import SequenceGroupNorm
from .hilbert_utils import flatten_3d_by_curve, unflatten_3d_by_curve


class MambaBottleneckBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int | None = None,
        attention_type: str = "off",
        attention_window: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        curve: str = "hilbert",
        max_groups: int = 8,
        use_glu: bool = True,
    ) -> None:
        super().__init__()
        self.curve = curve
        _ = num_heads
        _ = int(attention_window)
        if str(attention_type).lower() not in ("none", "off"):
            warnings.warn(
                "attention_type is ignored: bottleneck attention path has been removed.",
                RuntimeWarning,
            )
        self.mamba_norm = SequenceGroupNorm(dim, max_groups=max_groups)
        self.mamba = Mamba2(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=min(8, dim),
        )
        self.out_proj = nn.Linear(dim, dim)
        self.use_glu = bool(use_glu)
        if self.use_glu:
            self.mamba_gate = nn.Sequential(nn.Linear(dim, dim * 2), nn.GLU())
        else:
            self.mamba_gate = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        hilbert_indices: torch.Tensor | None = None,
        curve: str | None = None,
    ) -> torch.Tensor:
        b, c, d, h, w = x.shape
        use_curve = curve or self.curve

        if hilbert_indices is None:
            x_seq, sort_idx = flatten_3d_by_curve(x, curve=use_curve)
        else:
            sort_idx = hilbert_indices.to(x.device)
            x_seq = x.view(b, c, -1).transpose(1, 2).contiguous()
            x_seq = x_seq[:, sort_idx, :].contiguous()

        x_norm = self.mamba_norm(x_seq)
        mamba_update = self.mamba(x_norm)
        mamba_update = self.mamba_gate(mamba_update)
        mamba_update = self.out_proj(mamba_update)
        x_seq = x_seq + mamba_update

        x_grid = unflatten_3d_by_curve(x_seq, sort_idx, d, h, w)
        return x_grid.permute(0, 4, 1, 2, 3).contiguous()
