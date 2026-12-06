from __future__ import annotations

from functools import lru_cache
from importlib import import_module

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn
from torch.nn import functional

DEPTH_DIVISOR = 8
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2
MAX_GROUPS = 8
WINDOW_SIZE = 16


def _pick_group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SequenceGroupNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_pick_group_count(channels, MAX_GROUPS), channels)

    def forward(self, x: Tensor) -> Tensor:
        x_t = x.transpose(1, 2).unsqueeze(-1)
        return self.norm(x_t).squeeze(-1).transpose(1, 2)


class SoftPermutationLayer(nn.Module):
    def __init__(
        self, dim: int, window_size: int = 16, n_iters: int = 5, temperature: float = 0.1
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.n_iters = n_iters
        self.temperature = temperature
        hidden_dim = max(1, dim // 4)
        self.score_predictor = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, window_size),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        b, length, c = x.shape
        w = self.window_size
        pad_len = (w - (length % w)) % w
        if pad_len:
            x = torch.cat([x, x.new_zeros(b, pad_len, c)], dim=1)
        l_pad = x.shape[1]
        x_win = x.view(b, l_pad // w, w, c)
        log_alpha = self.score_predictor(x_win).float() / self.temperature
        for _ in range(self.n_iters):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
        perm_matrix = log_alpha.exp().to(x.dtype)
        x_sorted = torch.matmul(perm_matrix, x_win).view(b, l_pad, c)
        if pad_len:
            x_sorted = x_sorted[:, :length, :]
        return x_sorted, perm_matrix


def hilbert2d(
    x: npt.NDArray[np.int64], y: npt.NDArray[np.int64], bits: int
) -> npt.NDArray[np.int64]:
    x = x.astype(np.int64, copy=True)
    y = y.astype(np.int64, copy=True)
    full = (1 << bits) - 1
    distance = np.zeros_like(x)
    step = 1 << (bits - 1)
    while step > 0:
        rx = ((x & step) > 0).astype(np.int64)
        ry = ((y & step) > 0).astype(np.int64)
        distance += step * step * ((3 * rx) ^ ry)
        rotate = ry == 0
        flip = rotate & (rx == 1)
        x[flip] ^= full
        y[flip] ^= full
        swapped = x[rotate].copy()
        x[rotate] = y[rotate]
        y[rotate] = swapped
        step >>= 1
    return distance


@lru_cache(maxsize=64)
def cached_sort_idx_2d(height: int, width: int) -> Tensor:
    y, x = np.mgrid[0:height, 0:width]
    bits = max(1, int(np.ceil(np.log2(max(height, width)))))
    order = hilbert2d(x, y, bits).ravel()
    return torch.from_numpy(np.argsort(order, kind="stable").astype(np.int64))


class LightweightConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(x))


class LightweightUp2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = LightweightConv2d(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.upsample(x))


class ConvBlock2DGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = _pick_group_count(out_ch, MAX_GROUPS)
        self.block = nn.Sequential(
            LightweightConv2d(in_ch, out_ch),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            LightweightConv2d(out_ch, out_ch),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


def _mamba2(dim: int) -> nn.Module:
    mamba2 = import_module("mamba_ssm").Mamba2
    return mamba2(
        d_model=dim,
        d_state=MAMBA_D_STATE,
        d_conv=MAMBA_D_CONV,
        expand=MAMBA_EXPAND,
        headdim=min(8, dim),
    )


def _serialize(x: Tensor, sort_idx: Tensor) -> Tensor:
    b, c = x.shape[:2]
    return x.reshape(b, c, -1).transpose(1, 2)[:, sort_idx, :].contiguous()


def _restore(x_seq: Tensor, sort_idx: Tensor, height: int, width: int) -> Tensor:
    b, _, c = x_seq.shape
    x_seq = x_seq[:, torch.argsort(sort_idx), :]
    return x_seq.transpose(1, 2).reshape(b, c, height, width).contiguous()


class HSMEncoderBlock2D(nn.Module):
    def __init__(self, dim: int, window_size: int = WINDOW_SIZE) -> None:
        super().__init__()
        self.norm = SequenceGroupNorm(dim)
        self.soft_perm = SoftPermutationLayer(dim, window_size=window_size)
        self.mamba = _mamba2(dim)
        self.out_proj = nn.Linear(dim, dim)
        self.res_gate = nn.Sequential(nn.Linear(dim, dim * 2), nn.GLU())

    def forward(self, x: Tensor, sort_idx: Tensor) -> Tensor:
        b, c, height, width = x.shape
        l_orig = height * width
        x_seq = _serialize(x, sort_idx)
        x_norm = self.norm(x_seq)
        w_size = self.soft_perm.window_size
        pad_len = (w_size - (l_orig % w_size)) % w_size
        if pad_len:
            x_norm = torch.cat([x_norm, x_norm.new_zeros(b, pad_len, c)], dim=1)
        x_sorted_win, perm_matrix = self.soft_perm(x_norm)
        x_mamba = self.out_proj(self.mamba(x_sorted_win))
        l_pad = l_orig + pad_len
        x_mamba_win = x_mamba.view(b, l_pad // w_size, w_size, -1)
        x_resorted = torch.matmul(perm_matrix.transpose(-1, -2), x_mamba_win).view(b, l_pad, -1)
        if pad_len:
            x_resorted = x_resorted[:, :l_orig, :]
        x_out = self.res_gate(x_resorted) + x_seq
        return _restore(x_out, sort_idx, height, width)


class MambaBottleneckBlock2D(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mamba_norm = SequenceGroupNorm(dim)
        self.mamba = _mamba2(dim)
        self.out_proj = nn.Linear(dim, dim)
        self.mamba_gate = nn.Sequential(nn.Linear(dim, dim * 2), nn.GLU())

    def forward(self, x: Tensor, sort_idx: Tensor) -> Tensor:
        _, _, height, width = x.shape
        x_seq = _serialize(x, sort_idx)
        update = self.out_proj(self.mamba_gate(self.mamba(self.mamba_norm(x_seq))))
        return _restore(x_seq + update, sort_idx, height, width)


class HSMUNetBHI2D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        base_dim: int = 16,
        *,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision
        self.enc1 = ConvBlock2DGN(in_ch, base_dim)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock2DGN(base_dim, base_dim * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock2DGN(base_dim * 2, base_dim * 4)
        self.hsm3 = HSMEncoderBlock2D(base_dim * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock2DGN(base_dim * 4, base_dim * 8)
        self.mamba_bottleneck = MambaBottleneckBlock2D(base_dim * 8)
        self.up2 = LightweightUp2D(base_dim * 8, base_dim * 4)
        self.dec2 = ConvBlock2DGN(base_dim * 8, base_dim * 4)
        self.up1 = LightweightUp2D(base_dim * 4, base_dim * 2)
        self.dec1 = ConvBlock2DGN(base_dim * 4, base_dim * 2)
        self.up0 = LightweightUp2D(base_dim * 2, base_dim)
        self.dec0 = ConvBlock2DGN(base_dim * 2, base_dim)
        self.final = nn.Conv2d(base_dim, out_ch, 1)
        if deep_supervision:
            self.aux1 = nn.Conv2d(base_dim * 2, out_ch, 1)
            self.aux2 = nn.Conv2d(base_dim * 4, out_ch, 1)

    def _sort_idx(self, x: Tensor) -> Tensor:
        return cached_sort_idx_2d(int(x.shape[-2]), int(x.shape[-1])).to(x.device)

    def forward(self, x: Tensor, *, return_aux: bool = False) -> Tensor | tuple[Tensor, ...]:
        height, width = x.shape[-2:]
        pad_h = (-height) % DEPTH_DIVISOR
        pad_w = (-width) % DEPTH_DIVISOR
        if pad_h or pad_w:
            x = functional.pad(x, (0, pad_w, 0, pad_h))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e3 = self.hsm3(e3, self._sort_idx(e3))
        b = self.bottleneck(self.pool3(e3))
        b = self.mamba_bottleneck(b, self._sort_idx(b))
        d2 = self.dec2(torch.cat([self.up2(b), e3], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e2], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e1], dim=1))
        logits = self.final(d0)[..., :height, :width]
        if not (self.deep_supervision and return_aux):
            return logits
        aux1 = self.aux1(d1)[..., : (height + 1) // 2, : (width + 1) // 2]
        aux2 = self.aux2(d2)[..., : (height + 3) // 4, : (width + 3) // 4]
        return logits, aux1, aux2
