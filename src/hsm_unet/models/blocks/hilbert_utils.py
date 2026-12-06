import numpy as np
import torch
from functools import lru_cache

try:
    import torch._dynamo as _dynamo
except Exception:  # pragma: no cover
    _dynamo = None


def _expand_bits(v):
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton3d(x, y, z):
    return (_expand_bits(x) | (_expand_bits(y) << 1) | (_expand_bits(z) << 2)).astype(np.uint32)


def hilbert3d(x, y, z, bits):
    x_arr, y_arr, z_arr = np.broadcast_arrays(x, y, z)
    out_shape = x_arr.shape
    if bits <= 0:
        return np.zeros(out_shape, dtype=np.uint64)
    if bits * 3 > 63:
        raise ValueError("hilbert3d supports up to 21 bits per axis with uint64 distances")

    X = np.stack(
        [
            x_arr.astype(np.uint64, copy=False).ravel(),
            y_arr.astype(np.uint64, copy=False).ravel(),
            z_arr.astype(np.uint64, copy=False).ravel(),
        ],
        axis=0,
    ).copy()

    M = np.uint64(1 << (bits - 1))
    Q = M
    while Q > 1:
        P = Q - np.uint64(1)
        for axis in range(3):
            mask = (X[axis] & Q) != 0
            X[0, mask] ^= P
            if np.any(~mask):
                t = (X[0, ~mask] ^ X[axis, ~mask]) & P
                X[0, ~mask] ^= t
                X[axis, ~mask] ^= t
        Q >>= np.uint64(1)

    X[1] ^= X[0]
    X[2] ^= X[1]
    t = np.zeros(X.shape[1], dtype=np.uint64)
    Q = M
    while Q > 1:
        mask = (X[2] & Q) != 0
        t[mask] ^= Q - np.uint64(1)
        Q >>= np.uint64(1)
    X ^= t

    h = np.zeros(X.shape[1], dtype=np.uint64)
    for bit in range(bits - 1, -1, -1):
        h = (h << np.uint64(1)) | ((X[0] >> np.uint64(bit)) & np.uint64(1))
        h = (h << np.uint64(1)) | ((X[1] >> np.uint64(bit)) & np.uint64(1))
        h = (h << np.uint64(1)) | ((X[2] >> np.uint64(bit)) & np.uint64(1))
    return h.reshape(out_shape)


@lru_cache(maxsize=64)
def cached_sort_idx(D: int, H: int, W: int, curve: str = "hilbert"):
    z, y, x = np.mgrid[0:D, 0:H, 0:W]
    if curve == "hilbert":
        bits = int(np.ceil(np.log2(max(D, H, W))))
        order = hilbert3d(x, y, z, bits).ravel()
    elif curve == "morton":
        order = morton3d(x.ravel(), y.ravel(), z.ravel())
    elif curve == "raster":
        order = np.arange(D * H * W, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported serialization curve: {curve}")
    return torch.from_numpy(np.argsort(order).astype(np.int64))


if _dynamo is not None:
    @_dynamo.disable
    @lru_cache(maxsize=64)
    def cached_sort_idx_device(D: int, H: int, W: int, curve: str = "hilbert", device: str = "cpu"):
        idx = cached_sort_idx(D, H, W, curve)
        return idx.to(torch.device(device))
else:
    @lru_cache(maxsize=64)
    def cached_sort_idx_device(D: int, H: int, W: int, curve: str = "hilbert", device: str = "cpu"):
        idx = cached_sort_idx(D, H, W, curve)
        return idx.to(torch.device(device))


def flatten_3d_by_curve(x: torch.Tensor, curve: str = "hilbert"):
    B, C, D, H, W = x.shape
    sort_idx = cached_sort_idx_device(D, H, W, curve, device=str(x.device))
    x_flat = x.view(B, C, -1)[:, :, sort_idx]
    return x_flat.permute(0, 2, 1).contiguous(), sort_idx


def unflatten_3d_by_curve(x_seq: torch.Tensor, sort_idx: torch.Tensor, D: int, H: int, W: int):
    B, N, C = x_seq.shape
    inv = torch.argsort(sort_idx)
    x_seq = x_seq[:, inv, :]
    return x_seq.view(B, D, H, W, C)
