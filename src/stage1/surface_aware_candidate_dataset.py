import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors


# -------------------------
# 1. 法向估计（PCA）
# -------------------------
def estimate_normals(points, k=32):
    nbrs = NearestNeighbors(n_neighbors=min(k, len(points)), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    normals = np.zeros_like(points)

    for i in range(len(points)):
        neighbors = points[indices[i]]
        centroid = neighbors.mean(axis=0)
        cov = (neighbors - centroid).T @ (neighbors - centroid)

        # PCA 最小特征值方向
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]

        normals[i] = normal

    # 归一化
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    return normals.astype(np.float32)


# -------------------------
# 2. Surface-aware KNN
# -------------------------
def build_surface_knn_indices(points, normals, k_neighbors, cos_thresh=0.8):
    num_points = len(points)

    # 多取一点候选（防止筛掉后不够）
    nbrs = NearestNeighbors(
        n_neighbors=min(k_neighbors * 3, num_points),
        algorithm="kd_tree"
    )
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    final_indices = np.zeros((num_points, k_neighbors), dtype=np.int64)

    for i in range(num_points):
        ni = normals[i]
        candidates = indices[i]

        valid = []
        for j in candidates:
            nj = normals[j]
            if np.dot(ni, nj) > cos_thresh:
                valid.append(j)
            if len(valid) >= k_neighbors:
                break

        # 不够就补（保证shape一致）
        if len(valid) < k_neighbors:
            valid += list(candidates[: (k_neighbors - len(valid))])

        final_indices[i] = valid[:k_neighbors]

    return final_indices


# -------------------------
# 3. Dataset
# -------------------------
class SurfaceAwareCandidateDataset(Dataset):
    def __init__(
        self,
        csv_files,
        small_k=16,
        large_k=32,
        normal_k=32,
        cos_thresh=0.8
    ):
        self.csv_files = [Path(p) for p in csv_files]
        self.small_k = small_k
        self.large_k = large_k
        self.normal_k = normal_k
        self.cos_thresh = cos_thresh

        self.frames = []
        self.points = []
        self.normals = []
        self.small_indices = []
        self.large_indices = []
        self.lengths = []

        for csv_file in self.csv_files:
            df = pd.read_csv(csv_file)

            pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)

            # -------------------------
            # 估计法向（关键新增）
            # -------------------------
            normals = estimate_normals(pts, k=self.normal_k)

            # -------------------------
            # surface-aware KNN
            # -------------------------
            small_idx = build_surface_knn_indices(
                pts, normals, self.small_k, self.cos_thresh
            )
            large_idx = build_surface_knn_indices(
                pts, normals, self.large_k, self.cos_thresh
            )

            self.frames.append(df)
            self.points.append(pts)
            self.normals.append(normals)
            self.small_indices.append(small_idx)
            self.large_indices.append(large_idx)
            self.lengths.append(len(df))

        self.cum_lengths = np.cumsum([0] + self.lengths)

    def __len__(self):
        return int(sum(self.lengths))

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cum_lengths, idx, side="right") - 1
        local_idx = idx - self.cum_lengths[file_idx]

        df = self.frames[file_idx]
        pts = self.points[file_idx]
        normals = self.normals[file_idx]

        center = pts[local_idx]

        patch_small = pts[self.small_indices[file_idx][local_idx]] - center[None, :]
        patch_large = pts[self.large_indices[file_idx][local_idx]] - center[None, :]

        normal_center = normals[local_idx]
        normal_patch = normals[self.small_indices[file_idx][local_idx]]

        row = df.iloc[local_idx]

        return {
            "points": torch.from_numpy(center),

            "patch_small": torch.from_numpy(patch_small),
            "patch_large": torch.from_numpy(patch_large),

            # ⭐ 新增：法向信息
            "normal": torch.from_numpy(normal_center),
            "normal_patch": torch.from_numpy(normal_patch),

            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "coarse_score": torch.tensor(float(row["coarse_score"]), dtype=torch.float32),
        }