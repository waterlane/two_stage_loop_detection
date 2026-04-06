import torch
import torch.nn as nn


class SetAbstractionMSG(nn.Module):
    def __init__(self, in_channels, mlp_channels):
        super().__init__()
        layers = []
        last_c = in_channels
        for out_c in mlp_channels:
            layers.append(nn.Conv1d(last_c, out_c, kernel_size=1))
            layers.append(nn.BatchNorm1d(out_c))
            layers.append(nn.ReLU(inplace=True))
            last_c = out_c
        self.mlp = nn.Sequential(*layers)

    def forward(self, patch):
        feat = patch.transpose(1, 2).contiguous()
        feat = self.mlp(feat)
        return torch.max(feat, dim=2).values


class PointNet2CoarseBoundaryClassifier(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.small_branch = SetAbstractionMSG(3, [32, 64, emb_dim])
        self.large_branch = SetAbstractionMSG(3, [32, 64, emb_dim])
        self.center_embed = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.score_embed = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 16),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(emb_dim * 2 + 32 + 16, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, center_points, patch_small, patch_large, coarse_score):
        if center_points.dim() == 1:
            center_points = center_points.unsqueeze(0)
        if patch_small.dim() == 2:
            patch_small = patch_small.unsqueeze(0)
        if patch_large.dim() == 2:
            patch_large = patch_large.unsqueeze(0)
        if coarse_score.dim() == 0:
            coarse_score = coarse_score.unsqueeze(0)
        if coarse_score.dim() == 1:
            coarse_score = coarse_score.unsqueeze(1)

        small_feat = self.small_branch(patch_small)
        large_feat = self.large_branch(patch_large)
        center_feat = self.center_embed(center_points)
        score_feat = self.score_embed(coarse_score)
        fused = torch.cat([center_feat, small_feat, large_feat, score_feat], dim=1)
        return self.head(fused).squeeze(-1)
