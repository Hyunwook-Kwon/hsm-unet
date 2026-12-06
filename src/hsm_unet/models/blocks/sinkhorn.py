import torch
import torch.nn as nn


class SoftPermutationLayer(nn.Module):
    def __init__(self, dim, window_size=16, n_iters=5, temperature=0.1):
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

    def forward(self, x):
        b, l, c = x.shape
        w = self.window_size
        if w <= 0:
            raise ValueError("window_size must be a positive integer.")

        pad_len = (w - (l % w)) % w
        if pad_len:
            pad = x.new_zeros(b, pad_len, c)
            x = torch.cat([x, pad], dim=1)
        l_pad = x.shape[1]

        x_win = x.view(b, l_pad // w, w, c)
        logits = self.score_predictor(x_win)

        log_alpha = logits.float() / self.temperature
        for _ in range(self.n_iters):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)

        perm_matrix = log_alpha.exp().to(x.dtype)
        x_sorted = torch.matmul(perm_matrix, x_win).view(b, l_pad, c)
        if pad_len:
            x_sorted = x_sorted[:, :l, :]
        return x_sorted, perm_matrix

    def set_temperature(self, temperature: float) -> None:
        temperature = float(temperature)
        if temperature <= 0:
            temperature = 1e-6
        self.temperature = temperature


class IdentityPermutationLayer(nn.Module):
    def __init__(self, window_size=16):
        super().__init__()
        self.window_size = window_size

    def forward(self, x):
        b, l, c = x.shape
        w = self.window_size
        if w <= 0:
            raise ValueError("window_size must be a positive integer.")

        pad_len = (w - (l % w)) % w
        if pad_len:
            pad = x.new_zeros(b, pad_len, c)
            x = torch.cat([x, pad], dim=1)
        l_pad = x.shape[1]
        x_win = x.view(b, l_pad // w, w, c)
        eye = torch.eye(w, device=x.device, dtype=x.dtype).view(1, 1, w, w)
        perm_matrix = eye.expand(b, l_pad // w, w, w)
        x_sorted = x_win.reshape(b, l_pad, c)
        if pad_len:
            x_sorted = x_sorted[:, :l, :]
        return x_sorted, perm_matrix

    def set_temperature(self, temperature: float) -> None:
        return None
