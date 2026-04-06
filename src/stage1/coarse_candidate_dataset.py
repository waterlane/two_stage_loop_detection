from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from coarse_boundary_utils import build_knn_indices


class CoarseCandidateDataset(Dataset):
    def __init__(
        self,
        csv_files,
        small_k=16,
        large_k=32,
        max_points_per_file=0,
        sample_seed=42,
        use_gpu_knn=False,
        gpu_knn_chunk_size=1024,
        show_knn_progress=False,
        knn_progress_interval_sec=5.0,
    ):
        self.csv_files = [Path(p) for p in csv_files]
        self.small_k = small_k
        self.large_k = large_k
        self.max_points_per_file = int(max_points_per_file)
        self.sample_seed = int(sample_seed)
        self.use_gpu_knn = bool(use_gpu_knn)
        self.gpu_knn_chunk_size = int(gpu_knn_chunk_size)
        self.show_knn_progress = bool(show_knn_progress)
        self.knn_progress_interval_sec = float(knn_progress_interval_sec)
        self.frames = []
        self.points = []
        self.labels = []
        self.coarse_scores = []
        self.small_indices = []
        self.large_indices = []
        self.lengths = []

        start_t = time.time()
        progress = tqdm(self.csv_files, desc="Precompute CSV+KNN", leave=True)
        total_pts = 0
        for file_i, csv_file in enumerate(progress):
            t0 = time.time()
            # Only load columns used by training to reduce I/O and memory pressure.
            df = pd.read_csv(csv_file, usecols=["x", "y", "z", "label", "coarse_score"])

            if self.max_points_per_file > 0 and len(df) > self.max_points_per_file:
                rng = np.random.default_rng(self.sample_seed + file_i)
                sel = rng.choice(len(df), size=self.max_points_per_file, replace=False)
                sel.sort()
                df = df.iloc[sel].reset_index(drop=True)

            pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
            self.frames.append(df[["label", "coarse_score"]])
            self.points.append(pts)
            self.labels.append(df["label"].to_numpy(dtype=np.float32))
            self.coarse_scores.append(df["coarse_score"].to_numpy(dtype=np.float32))
            self.small_indices.append(
                build_knn_indices(
                    pts,
                    self.small_k,
                    use_gpu=self.use_gpu_knn,
                    gpu_chunk_size=self.gpu_knn_chunk_size,
                    show_progress=self.show_knn_progress,
                    progress_desc=f"{csv_file.name}:k={self.small_k}",
                    progress_interval_sec=self.knn_progress_interval_sec,
                )
            )
            self.large_indices.append(
                build_knn_indices(
                    pts,
                    self.large_k,
                    use_gpu=self.use_gpu_knn,
                    gpu_chunk_size=self.gpu_knn_chunk_size,
                    show_progress=self.show_knn_progress,
                    progress_desc=f"{csv_file.name}:k={self.large_k}",
                    progress_interval_sec=self.knn_progress_interval_sec,
                )
            )
            self.lengths.append(len(df))
            total_pts += len(df)
            progress.set_postfix(
                file=csv_file.name,
                points=len(df),
                total_points=total_pts,
                sec=round(time.time() - t0, 2),
            )
        progress.close()

        self.cum_lengths = np.cumsum([0] + self.lengths)
        elapsed = time.time() - start_t
        print(
            f"[Dataset] precompute done: files={len(self.csv_files)}, "
            f"points={int(sum(self.lengths))}, small_k={self.small_k}, large_k={self.large_k}, "
            f"gpu_knn={self.use_gpu_knn}, time={elapsed:.2f}s"
        )

    def __len__(self):
        return int(sum(self.lengths))

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cum_lengths, idx, side="right") - 1
        local_idx = idx - self.cum_lengths[file_idx]

        pts = self.points[file_idx]
        center = pts[local_idx]
        patch_small = pts[self.small_indices[file_idx][local_idx]] - center[None, :]
        patch_large = pts[self.large_indices[file_idx][local_idx]] - center[None, :]
        return {
            "points": torch.from_numpy(center),
            "patch_small": torch.from_numpy(patch_small),
            "patch_large": torch.from_numpy(patch_large),
            "label": torch.tensor(float(self.labels[file_idx][local_idx]), dtype=torch.float32),
            "coarse_score": torch.tensor(float(self.coarse_scores[file_idx][local_idx]), dtype=torch.float32),
        }
