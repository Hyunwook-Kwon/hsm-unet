from __future__ import annotations


import torch
import torch.nn.functional as F


def _cfg_value(cfg, key, default):
    if not isinstance(cfg, dict):
        return default
    return cfg.get(key, default)


def _rand_uniform(low, high):
    return (high - low) * torch.rand(1).item() + low


def _maybe(prob: float) -> bool:
    return torch.rand(1).item() < prob


def _center_crop_or_pad(tensor: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
    orig_ndim = tensor.ndim
    if orig_ndim == 3:
        tensor = tensor.unsqueeze(0)
    c, h, w, d = tensor.shape
    th, tw, td = target_shape
    out = tensor.new_zeros((c, th, tw, td))

    src_h0 = max(0, (h - th) // 2)
    src_w0 = max(0, (w - tw) // 2)
    src_d0 = max(0, (d - td) // 2)
    dst_h0 = max(0, (th - h) // 2)
    dst_w0 = max(0, (tw - w) // 2)
    dst_d0 = max(0, (td - d) // 2)
    h_len = min(h, th)
    w_len = min(w, tw)
    d_len = min(d, td)

    out[
        :,
        dst_h0 : dst_h0 + h_len,
        dst_w0 : dst_w0 + w_len,
        dst_d0 : dst_d0 + d_len,
    ] = tensor[
        :,
        src_h0 : src_h0 + h_len,
        src_w0 : src_w0 + w_len,
        src_d0 : src_d0 + d_len,
    ]

    if orig_ndim == 3:
        return out.squeeze(0)
    return out


def _resize_tensor(
    tensor: torch.Tensor,
    size: tuple[int, int, int],
    mode: str,
) -> torch.Tensor:
    orig_ndim = tensor.ndim
    if orig_ndim == 3:
        tensor = tensor.unsqueeze(0)
    t = tensor.unsqueeze(0).permute(0, 1, 4, 2, 3)
    if mode == "nearest":
        out = F.interpolate(t, size=(size[2], size[0], size[1]), mode=mode)
    else:
        out = F.interpolate(
            t,
            size=(size[2], size[0], size[1]),
            mode=mode,
            align_corners=False,
        )
    out = out.permute(0, 1, 3, 4, 2).squeeze(0)
    if orig_ndim == 3:
        return out.squeeze(0)
    return out


def _gaussian_kernel1d(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(round(2.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _gaussian_blur_3d(image: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return image
    kernel = _gaussian_kernel1d(sigma, device=image.device, dtype=image.dtype)
    k = kernel.numel()
    c = image.shape[0]
    img = image.unsqueeze(0).permute(0, 1, 4, 2, 3)
    kd = kernel.view(1, 1, k, 1, 1).repeat(c, 1, 1, 1, 1)
    kh = kernel.view(1, 1, 1, k, 1).repeat(c, 1, 1, 1, 1)
    kw = kernel.view(1, 1, 1, 1, k).repeat(c, 1, 1, 1, 1)
    pad = (k // 2, k // 2)
    img = F.conv3d(img, kd, padding=(pad[0], 0, 0), groups=c)
    img = F.conv3d(img, kh, padding=(0, pad[0], 0), groups=c)
    img = F.conv3d(img, kw, padding=(0, 0, pad[0]), groups=c)
    return img.squeeze(0).permute(0, 2, 3, 1)


def _elastic_deform_3d(
    img: torch.Tensor,
    tgt,
    dist,
    alpha: float = 180.0,
    sigma: float = 9.0,
) -> tuple:
    c, h, w, d = img.shape
    device, dtype = img.device, img.dtype

    def make_field(size):
        raw = torch.rand(1, 1, *size, device=device, dtype=dtype) * 2 - 1
        kernel = _gaussian_kernel1d(sigma, device=device, dtype=dtype)
        k = kernel.numel()
        pad = k // 2
        kH = kernel.view(1, 1, k, 1, 1)
        kW = kernel.view(1, 1, 1, k, 1)
        kD = kernel.view(1, 1, 1, 1, k)
        raw = F.conv3d(raw, kH, padding=(pad, 0, 0))
        raw = F.conv3d(raw, kW, padding=(0, pad, 0))
        raw = F.conv3d(raw, kD, padding=(0, 0, pad))
        raw = raw[0, 0]
        return raw * alpha

    dH = make_field((h, w, d))
    dW = make_field((h, w, d))
    dD = make_field((h, w, d))

    grid_h = torch.linspace(-1, 1, h, device=device, dtype=dtype)
    grid_w = torch.linspace(-1, 1, w, device=device, dtype=dtype)
    grid_d = torch.linspace(-1, 1, d, device=device, dtype=dtype)
    gh, gw, gd = torch.meshgrid(grid_h, grid_w, grid_d, indexing="ij")

    norm_h = 2.0 / max(h - 1, 1)
    norm_w = 2.0 / max(w - 1, 1)
    norm_d = 2.0 / max(d - 1, 1)

    gh = (gh + dH * norm_h).clamp(-1, 1)
    gw = (gw + dW * norm_w).clamp(-1, 1)
    gd = (gd + dD * norm_d).clamp(-1, 1)

    grid = torch.stack([gd, gw, gh], dim=-1).unsqueeze(0)

    img_out = F.grid_sample(
        img.unsqueeze(0).permute(0, 1, 4, 2, 3),
        grid.permute(0, 3, 1, 2, 4),
        mode="bilinear", align_corners=True, padding_mode="border"
    ).permute(0, 1, 3, 4, 2).squeeze(0)

    tgt_out = tgt
    if tgt is not None:
        t4d = tgt.ndim == 4
        t = tgt if t4d else tgt.unsqueeze(0)
        tgt_out = F.grid_sample(
            t.float().unsqueeze(0).permute(0, 1, 4, 2, 3),
            grid.permute(0, 3, 1, 2, 4),
            mode="nearest", align_corners=True, padding_mode="border"
        ).permute(0, 1, 3, 4, 2).squeeze(0)
        if not t4d:
            tgt_out = tgt_out.squeeze(0)
        tgt_out = tgt_out.to(tgt.dtype)

    dist_out = dist
    if dist is not None:
        dist_out = F.grid_sample(
            dist.unsqueeze(0).permute(0, 1, 4, 2, 3),
            grid.permute(0, 3, 1, 2, 4),
            mode="bilinear", align_corners=True, padding_mode="border"
        ).permute(0, 1, 3, 4, 2).squeeze(0)

    return img_out, tgt_out, dist_out

def apply_nnunet_augmentations(
    image: torch.Tensor,
    mask: torch.Tensor | None = None,
    dist_map: torch.Tensor | None = None,
    cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    cfg = cfg or {}
    img = image
    tgt = mask
    dist = dist_map

    mirror_prob = float(_cfg_value(cfg, "mirror_prob", 0.5))
    mirror_axes = _cfg_value(cfg, "mirror_axes", [0, 1, 2])
    rotate_prob = float(_cfg_value(cfg, "rotate90_prob", 0.2))
    scale_prob = float(_cfg_value(cfg, "scale_prob", 0.2))
    scale_range = _cfg_value(cfg, "scale_range", [0.85, 1.25])

    if mirror_axes and mirror_prob > 0:
        for axis in mirror_axes:
            if _maybe(mirror_prob):
                img = torch.flip(img, dims=(axis + 1,))
                if tgt is not None:
                    tgt_axis = axis + (1 if tgt.ndim == 4 else 0)
                    tgt = torch.flip(tgt, dims=(tgt_axis,))
                if dist is not None:
                    dist = torch.flip(dist, dims=(axis + 1,))

    if rotate_prob > 0 and _maybe(rotate_prob):
        h, w, d = img.shape[1:]
        axes = []
        if h == w:
            axes.append((0, 1))
        if h == d:
            axes.append((0, 2))
        if w == d:
            axes.append((1, 2))
        if axes:
            ax = axes[int(torch.randint(0, len(axes), (1,)).item())]
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                img = torch.rot90(img, k, dims=(ax[0] + 1, ax[1] + 1))
                if tgt is not None:
                    offset = 1 if tgt.ndim == 4 else 0
                    tgt = torch.rot90(tgt, k, dims=(ax[0] + offset, ax[1] + offset))
                if dist is not None:
                    dist = torch.rot90(dist, k, dims=(ax[0] + 1, ax[1] + 1))

    if scale_prob > 0 and _maybe(scale_prob):
        scale = _rand_uniform(float(scale_range[0]), float(scale_range[1]))
        h, w, d = img.shape[1:]
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        new_d = max(1, int(round(d * scale)))
        img = _resize_tensor(img, (new_h, new_w, new_d), mode="trilinear")
        img = _center_crop_or_pad(img, (h, w, d))
        if tgt is not None:
            tgt_mode = "nearest"
            tgt = _resize_tensor(tgt, (new_h, new_w, new_d), mode=tgt_mode)
            tgt = _center_crop_or_pad(tgt, (h, w, d))
        if dist is not None:
            dist = _resize_tensor(dist, (new_h, new_w, new_d), mode="trilinear")
            dist = _center_crop_or_pad(dist, (h, w, d))


    elastic_prob = float(_cfg_value(cfg, "elastic_deform_prob", 0.0))
    elastic_alpha = float(_cfg_value(cfg, "elastic_alpha", 180.0))
    elastic_sigma = float(_cfg_value(cfg, "elastic_sigma", 9.0))
    if elastic_prob > 0 and _maybe(elastic_prob):
        img, tgt, dist = _elastic_deform_3d(img, tgt, dist, alpha=elastic_alpha, sigma=elastic_sigma)

    gamma_prob = float(_cfg_value(cfg, "gamma_prob", 0.2))
    gamma_range = _cfg_value(cfg, "gamma_range", [0.7, 1.5])
    if gamma_prob > 0 and _maybe(gamma_prob):
        gamma = _rand_uniform(float(gamma_range[0]), float(gamma_range[1]))
        img = torch.sign(img) * torch.abs(img).clamp_min(1e-6).pow(gamma)

    scale_intensity_prob = float(
        _cfg_value(cfg, "scale_intensity_prob", _cfg_value(cfg, "brightness_prob", 0.2))
    )
    scale_intensity_range = _cfg_value(
        cfg, "scale_intensity_range", _cfg_value(cfg, "brightness_range", [0.7, 1.3])
    )
    if scale_intensity_prob > 0 and _maybe(scale_intensity_prob):
        factor = _rand_uniform(
            float(scale_intensity_range[0]), float(scale_intensity_range[1])
        )
        img = img * factor

    contrast_prob = float(_cfg_value(cfg, "contrast_prob", 0.2))
    contrast_range = _cfg_value(cfg, "contrast_range", [0.7, 1.3])
    if contrast_prob > 0 and _maybe(contrast_prob):
        factor = _rand_uniform(float(contrast_range[0]), float(contrast_range[1]))
        mean = img.mean(dim=(1, 2, 3), keepdim=True)
        img = (img - mean) * factor + mean

    shift_prob = float(
        _cfg_value(cfg, "shift_intensity_prob", _cfg_value(cfg, "shift_prob", 0.0))
    )
    shift_range = _cfg_value(
        cfg, "shift_intensity_range", _cfg_value(cfg, "shift_range", [-0.1, 0.1])
    )
    if shift_prob > 0 and _maybe(shift_prob):
        shift = _rand_uniform(float(shift_range[0]), float(shift_range[1]))
        img = img + shift

    noise_prob = float(_cfg_value(cfg, "noise_prob", 0.15))
    noise_std = _cfg_value(cfg, "noise_std", [0.0, 0.05])
    if noise_prob > 0 and _maybe(noise_prob):
        std = _rand_uniform(float(noise_std[0]), float(noise_std[1]))
        img = img + torch.randn_like(img) * std

    blur_prob = float(_cfg_value(cfg, "blur_prob", 0.1))
    blur_sigma = _cfg_value(cfg, "blur_sigma", [0.5, 1.0])
    if blur_prob > 0 and _maybe(blur_prob):
        sigma = _rand_uniform(float(blur_sigma[0]), float(blur_sigma[1]))
        img = _gaussian_blur_3d(img, sigma)

    return img, tgt, dist
