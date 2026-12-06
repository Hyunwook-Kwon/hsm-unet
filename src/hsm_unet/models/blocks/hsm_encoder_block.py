import torch
import torch.nn as nn

from mamba_ssm import Mamba2

from .base_blocks import SequenceGroupNorm
from .sinkhorn import IdentityPermutationLayer, SoftPermutationLayer
from .hilbert_utils import flatten_3d_by_curve


class HSMEncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: int = 16,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        max_groups: int = 8,
        use_glu: bool = True,
        use_sinkhorn: bool = True,
        use_hsm_mamba: bool = True,
    ) -> None:
        super().__init__()
        self.norm = SequenceGroupNorm(dim, max_groups=max_groups)
        self.use_sinkhorn = bool(use_sinkhorn)
        self.use_hsm_mamba = bool(use_hsm_mamba)
        if self.use_sinkhorn:
            self.soft_perm = SoftPermutationLayer(dim, window_size=window_size)
        else:
            self.soft_perm = IdentityPermutationLayer(window_size=window_size)
        if self.use_hsm_mamba:
            self.mamba = Mamba2(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=min(8, dim),
            )
            self.out_proj = nn.Linear(dim, dim)
        else:
            self.mamba = nn.Identity()
            self.out_proj = nn.Identity()
        self.use_glu = bool(use_glu)
        if self.use_glu:
            self.res_gate = nn.Sequential(nn.Linear(dim, dim * 2), nn.GLU())
        else:
            self.res_gate = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        hilbert_indices: torch.Tensor | None = None,
        curve: str = "hilbert",
    ) -> torch.Tensor:
        b, c, d, h, w = x.shape
        l_orig = d * h * w

        if hilbert_indices is None:
            x_seq, sort_idx = flatten_3d_by_curve(x, curve=curve)
        else:
            sort_idx = hilbert_indices.to(x.device)
            x_seq = x.view(b, c, -1).transpose(1, 2).contiguous()
            x_seq = x_seq[:, sort_idx, :]

        x_norm = self.norm(x_seq)
        w_size = self.soft_perm.window_size
        pad_len = (w_size - (l_orig % w_size)) % w_size
        if pad_len > 0:
            x_norm = torch.cat([x_norm, x_norm.new_zeros(b, pad_len, c)], dim=1)

        x_sorted_win, perm_matrix = self.soft_perm(x_norm)

        x_mamba = self.mamba(x_sorted_win)
        x_mamba = self.out_proj(x_mamba)

        l_pad = l_orig + pad_len
        x_mamba_win = x_mamba.view(b, l_pad // w_size, w_size, -1)
        x_resorted_win = torch.matmul(perm_matrix.transpose(-1, -2), x_mamba_win)
        x_resorted = x_resorted_win.view(b, l_pad, -1)

        if pad_len > 0:
            x_resorted = x_resorted[:, :l_orig, :]

        x_resorted = self.res_gate(x_resorted)
        x_out = x_resorted + x_seq

        inv = torch.argsort(sort_idx)
        x_out = x_out[:, inv, :].transpose(1, 2).contiguous()
        return x_out.view(b, c, d, h, w)
