import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# -------------------------
# 1. 法向估计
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

        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]

        normals[i] = normal

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    return normals.astype(np.float32)


# -------------------------
# 2. surface-aware centroid score
# -------------------------
def compute_surface_offset_scores(points, normals, k=32, cos_thresh=0.8):
    nbrs = NearestNeighbors(n_neighbors=min(k * 3, len(points)), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(len(points), dtype=np.float32)

    for i in range(len(points)):
        ni = normals[i]
        candidates = indices[i]

        valid = []
        for j in candidates:
            if np.dot(ni, normals[j]) > cos_thresh:
                valid.append(j)
            if len(valid) >= k:
                break

        if len(valid) == 0:
            continue

        neighbors = points[valid]
        centroid = neighbors.mean(axis=0)

        scores[i] = np.linalg.norm(points[i] - centroid)

    return scores


# -------------------------
# 3. 选择候选
# -------------------------
def select_top_indices(scores, ratio=0.05, top_n=0):
    n = len(scores)
    if top_n > 0:
        keep = min(top_n, n)
    else:
        keep = max(int(n * ratio), 1)

    order = np.argsort(scores)[::-1]
    return order[:keep]


# -------------------------
# 4. 参数
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=0)

    parser.add_argument("--cos-thresh", type=float, default=0.8)

    parser.add_argument("--boundary-threshold", type=float, default=0.005)

    return parser.parse_args()


# -------------------------
# 5. 主函数
# -------------------------
def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))

    summary = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        pts = df[["x", "y", "z"]].to_numpy(np.float32)
        distance = df["distance"].to_numpy(np.float32)

        # ⭐ 新增：法向
        normals = estimate_normals(pts, k=args.k)

        # ⭐ 新增：surface-aware score
        scores = compute_surface_offset_scores(
            pts,
            normals,
            k=args.k,
            cos_thresh=args.cos_thresh
        )

        selected_idx = select_top_indices(
            scores,
            ratio=args.ratio,
            top_n=args.top_n
        )

        candidate_df = df.iloc[selected_idx].copy()

        # 保存新增信息
        candidate_df["coarse_score"] = scores[selected_idx]
        candidate_df["nx"] = normals[selected_idx, 0]
        candidate_df["ny"] = normals[selected_idx, 1]
        candidate_df["nz"] = normals[selected_idx, 2]

        # label（保持你原逻辑）
        candidate_df["label"] = (
            candidate_df["distance"] <= args.boundary_threshold
        ).astype("int64")

        out_path = output_dir / csv_path.name
        candidate_df.to_csv(out_path, index=False)

        summary.append({
            "file": csv_path.name,
            "total": len(df),
            "candidate": len(candidate_df),
            "positive": int(candidate_df["label"].sum())
        })

        print(f"{csv_path.name}: {len(candidate_df)} candidates")

    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()