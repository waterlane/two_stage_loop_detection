from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return residual + x


class PointEmbeddingNet(nn.Module):
    def __init__(self, in_dim: int = 4, embed_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.backbone = nn.Sequential(
            ResidualBlock(hidden_dim, hidden_dim * 2),
            ResidualBlock(hidden_dim, hidden_dim * 2),
            ResidualBlock(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            ResidualBlock(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        if x.dim() != 3:
            raise ValueError(f"expected (N,C) or (B,N,C), got {tuple(x.shape)}")

        h = self.stem(x)
        h = self.backbone(h)
        global_feat = h.max(dim=1, keepdim=True).values.expand(-1, h.shape[1], -1)
        h = self.fusion(torch.cat([h, global_feat], dim=-1))
        emb = self.head(h)
        emb = torch.nn.functional.normalize(emb, dim=-1)

        if squeeze:
            emb = emb.squeeze(0)
        return emb
