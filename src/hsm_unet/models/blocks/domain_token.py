from __future__ import annotations

import torch
import torch.nn as nn


class DomainConditioningToken(nn.Module):
    def __init__(self, channels: int, num_domains: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(num_domains, channels)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor | None) -> torch.Tensor:
        if domain_id is None:
            return x
        bias = self.embedding(domain_id).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x + bias
