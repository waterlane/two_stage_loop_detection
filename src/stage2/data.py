from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class Sample:
    points: np.ndarray
    boundary_mask: np.ndarray
    instance_label: np.ndarray
    sample_name: str


def list_sample_files(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data dir not found: {root}")
    files = sorted(root.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz samples found under {root}")
    return files


def load_sample(path: str | Path) -> Sample:
    p = Path(path)
    with np.load(p, allow_pickle=True) as d:
        if "points" in d:
            points = d["points"].astype(np.float32)
        elif "xyz" in d:
            points = d["xyz"].astype(np.float32)
        else:
            raise KeyError(f"{p} missing points/xyz")

        if "boundary_mask" in d:
            boundary_mask = d["boundary_mask"].astype(np.bool_)
        elif "loop_labels" in d:
            boundary_mask = (d["loop_labels"].astype(np.int64) >= 0)
        else:
            raise KeyError(f"{p} missing boundary_mask/loop_labels")

        if "instance_label" in d:
            instance_label = d["instance_label"].astype(np.int64)
        elif "loop_labels" in d:
            instance_label = d["loop_labels"].astype(np.int64)
        else:
            raise KeyError(f"{p} missing instance_label/loop_labels")

    return Sample(
        points=points,
        boundary_mask=boundary_mask,
        instance_label=instance_label,
        sample_name=p.stem,
    )


def sample_boundary_points(
    points: np.ndarray,
    boundary_mask: np.ndarray,
    instance_label: np.ndarray,
    num_points: int,
    noise_fn_rate: float = 0.0,
    noise_fp_rate: float = 0.0,
    noise_sample_ratio: float = 0.0,
    use_boundary_mask_fp: bool = False,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced sampling over boundary points.

    Returns selected points and labels. If boundary points are few, all boundary points
    are used and the remainder is filled with additional boundary points (with replacement
    if needed) so the training batch size stays stable.
    """
    rng = np.random.default_rng(seed)
    clean_boundary_idx = np.where(boundary_mask & (instance_label >= 0))[0]
    boundary_fp_idx = np.where(boundary_mask & (instance_label < 0))[0] if use_boundary_mask_fp else np.empty((0,), dtype=np.int64)
    if clean_boundary_idx.size == 0:
        return np.empty((0, points.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

    # Inject train-time noise to mimic imperfect stage-1 candidates.
    # FN: randomly drop a fraction of true boundary candidates from sampling pool.
    # FP: add background points into pool with label -1 (ignored by discriminative loss).
    boundary_idx = clean_boundary_idx.copy()
    if noise_fn_rate > 0.0 and boundary_idx.size > 1:
        keep_count = int(np.ceil(boundary_idx.size * (1.0 - float(noise_fn_rate))))
        keep_count = max(1, min(keep_count, boundary_idx.size))
        if keep_count < boundary_idx.size:
            boundary_idx = rng.choice(boundary_idx, size=keep_count, replace=False)

    bg_idx = np.where(~boundary_mask)[0]
    fp_idx = np.empty((0,), dtype=np.int64)
    if noise_fp_rate > 0.0 and bg_idx.size > 0:
        fp_count = int(np.ceil(boundary_idx.size * float(noise_fp_rate)))
        fp_count = min(max(fp_count, 0), bg_idx.size)
        if fp_count > 0:
            fp_idx = rng.choice(bg_idx, size=fp_count, replace=False).astype(np.int64)

    if boundary_fp_idx.size > 0 and fp_idx.size > 0:
        fp_idx = np.unique(np.concatenate([boundary_fp_idx, fp_idx], axis=0)).astype(np.int64)
    elif boundary_fp_idx.size > 0:
        fp_idx = boundary_fp_idx.astype(np.int64)

    candidate_idx = np.concatenate([boundary_idx, fp_idx], axis=0) if fp_idx.size > 0 else boundary_idx
    if candidate_idx.size == 0:
        return np.empty((0, points.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

    candidate_labels = instance_label[candidate_idx].astype(np.int64)
    if fp_idx.size > 0:
        # Mark synthetic false positives as ignored labels.
        candidate_labels[-fp_idx.size :] = -1

    # Optionally force a noise quota inside each training batch.
    noise_quota = 0
    if noise_sample_ratio > 0.0 and fp_idx.size > 0:
        noise_quota = int(np.ceil(num_points * float(noise_sample_ratio)))
        noise_quota = min(max(noise_quota, 0), num_points)
    elif use_boundary_mask_fp and fp_idx.size > 0:
        # If using boundary-mask FPs directly and no explicit ratio is provided,
        # preserve the observed FP share in boundary candidates.
        fp_share = float(fp_idx.size / max(candidate_idx.size, 1))
        noise_quota = int(np.round(num_points * fp_share))
        noise_quota = min(max(noise_quota, 0), num_points)

    if boundary_idx.size == 0:
        return np.empty((0, points.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

    labels = instance_label[boundary_idx]
    unique_labels = np.unique(labels)

    if fp_idx.size > 0 and noise_quota > 0:
        noise_take = min(noise_quota, fp_idx.size)
        clean_take = max(num_points - noise_take, 0)
        chosen_noise = rng.choice(fp_idx, size=noise_take, replace=False)

        if clean_take <= 0:
            chosen = chosen_noise
        else:
            if boundary_idx.size >= clean_take:
                chosen_clean = rng.choice(boundary_idx, size=clean_take, replace=False)
            else:
                extra_clean = rng.choice(boundary_idx, size=clean_take - boundary_idx.size, replace=True)
                chosen_clean = np.concatenate([boundary_idx, extra_clean], axis=0)
            chosen = np.concatenate([chosen_clean, chosen_noise], axis=0)
        rng.shuffle(chosen)
        out_labels = instance_label[chosen].astype(np.int64)
        out_labels[np.isin(chosen, fp_idx)] = -1
        return points[chosen].astype(np.float32), out_labels

    if len(unique_labels) == 1 or boundary_idx.size <= num_points:
        if boundary_idx.size >= num_points:
            chosen = rng.choice(boundary_idx, size=num_points, replace=False)
        else:
            extra = rng.choice(boundary_idx, size=num_points - boundary_idx.size, replace=True)
            chosen = np.concatenate([boundary_idx, extra], axis=0)
            rng.shuffle(chosen)
        return points[chosen].astype(np.float32), instance_label[chosen].astype(np.int64)

    per_inst = max(1, num_points // len(unique_labels))
    chosen: list[np.ndarray] = []
    for lb in unique_labels:
        idx_lb = boundary_idx[labels == lb]
        take = min(per_inst, idx_lb.size)
        chosen.append(rng.choice(idx_lb, size=take, replace=False))

    chosen_idx = np.concatenate(chosen, axis=0)
    if chosen_idx.size < num_points:
        remain = np.setdiff1d(boundary_idx, chosen_idx, assume_unique=False)
        if remain.size == 0:
            extra = rng.choice(boundary_idx, size=num_points - chosen_idx.size, replace=True)
        elif remain.size >= num_points - chosen_idx.size:
            extra = rng.choice(remain, size=num_points - chosen_idx.size, replace=False)
        else:
            extra = rng.choice(boundary_idx, size=num_points - chosen_idx.size, replace=True)
        chosen_idx = np.concatenate([chosen_idx, extra], axis=0)

    rng.shuffle(chosen_idx)
    return points[chosen_idx].astype(np.float32), instance_label[chosen_idx].astype(np.int64)


def build_point_features(points: np.ndarray) -> np.ndarray:
    centered = points.astype(np.float32) - points.astype(np.float32).mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centered, axis=1, keepdims=True).max() + 1e-8
    normalized = centered / scale
    radius = np.linalg.norm(normalized, axis=1, keepdims=True)
    return np.concatenate([normalized, radius], axis=1).astype(np.float32)
