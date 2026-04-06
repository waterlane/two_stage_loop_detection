from __future__ import annotations

import torch
from torch.nn import functional as F


def discriminative_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    delta_var: float = 0.5,
    delta_dist: float = 1.5,
    var_weight: float = 1.0,
    dist_weight: float = 1.0,
    reg_weight: float = 0.001,
) -> torch.Tensor:
    """Instance discriminative loss for embedding clustering.

    embeddings: (N, D)
    labels: (N,), integer instance ids, negative values are ignored.
    """
    valid = labels >= 0
    if not torch.any(valid):
        return torch.tensor(0.0, device=embeddings.device)

    emb = embeddings[valid]
    lab = labels[valid].long()
    uniq = torch.unique(lab)
    if uniq.numel() == 0:
        return torch.tensor(0.0, device=embeddings.device)

    means = []
    var_terms = []
    for u in uniq:
        mask = lab == u
        emb_u = emb[mask]
        mu = emb_u.mean(dim=0)
        means.append(mu)
        dist = torch.norm(emb_u - mu, dim=1)
        var_terms.append(F.relu(dist - delta_var).pow(2).mean())

    var_loss = torch.stack(var_terms).mean() if var_terms else torch.tensor(0.0, device=embeddings.device)
    means_t = torch.stack(means, dim=0)

    if means_t.shape[0] > 1:
        dist_mat = torch.cdist(means_t, means_t, p=2)
        eye = torch.eye(dist_mat.shape[0], dtype=torch.bool, device=dist_mat.device)
        pair_dist = dist_mat[~eye]
        dist_loss = F.relu(2.0 * delta_dist - pair_dist).pow(2).mean()
    else:
        dist_loss = torch.tensor(0.0, device=embeddings.device)

    reg_loss = torch.norm(means_t, dim=1).mean()
    total = var_weight * var_loss + dist_weight * dist_loss + reg_weight * reg_loss
    return total
