import torch.nn as nn


def _pick_group_count(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SequenceGroupNorm(nn.Module):
    def __init__(self, channels: int, max_groups: int = 8) -> None:
        super().__init__()
        groups = _pick_group_count(channels, max_groups=max_groups)
        self.norm = nn.GroupNorm(groups, channels)

    def forward(self, x):
        x_t = x.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        x_t = self.norm(x_t)
        return x_t.squeeze(-1).squeeze(-1).transpose(1, 2)


class LightweightConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class LightweightUp3D(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        scale = tuple(float(s) for s in scale_factor) if isinstance(scale_factor, (list, tuple)) else scale_factor
        self.upsample = nn.Upsample(scale_factor=scale, mode="trilinear", align_corners=False)
        self.conv = LightweightConv3d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(self.upsample(x))


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            LightweightConv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.SiLU(inplace=True),
            LightweightConv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ConvBlock3DGN(nn.Module):
    def __init__(self, in_ch, out_ch, max_groups: int = 8):
        super().__init__()
        groups = _pick_group_count(out_ch, max_groups=max_groups)
        self.block = nn.Sequential(
            LightweightConv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            LightweightConv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)
