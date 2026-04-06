import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Label candidate points by distance to mesh boundary extracted from normalized OBJ"
    )
    p.add_argument("--normalized-dir", type=str, required=True)
    p.add_argument("--full-csv-dir", type=str, default="")
    p.add_argument("--full-ply-dir", type=str, default="")
    p.add_argument("--candidate-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--threshold", type=float, default=0.005)
    p.add_argument(
        "--edge-sample-step",
        type=float,
        default=0.0025,
        help="Sampling step on boundary edges for denser boundary point set",
    )
    p.add_argument(
        "--write-distance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to write distance column to output csv",
    )
    return p.parse_args()


def extract_boundary_samples(mesh_path: Path, edge_sample_step: float) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)

    if vertices.size == 0 or triangles.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    e01 = triangles[:, [0, 1]]
    e12 = triangles[:, [1, 2]]
    e20 = triangles[:, [2, 0]]
    edges = np.concatenate([e01, e12, e20], axis=0)
    edges = np.sort(edges, axis=1)

    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = uniq[counts == 1]
    if boundary_edges.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    b0 = vertices[boundary_edges[:, 0]]
    b1 = vertices[boundary_edges[:, 1]]

    samples = [b0, b1]
    if edge_sample_step > 0:
        seg_vec = b1 - b0
        seg_len = np.linalg.norm(seg_vec, axis=1)
        for i in range(len(boundary_edges)):
            L = float(seg_len[i])
            if L <= edge_sample_step:
                continue
            n_inner = int(np.ceil(L / edge_sample_step)) - 1
            if n_inner <= 0:
                continue
            t = (np.arange(1, n_inner + 1, dtype=np.float64) / (n_inner + 1.0)).reshape(-1, 1)
            pts = b0[i : i + 1] * (1.0 - t) + b1[i : i + 1] * t
            samples.append(pts)

    all_pts = np.concatenate(samples, axis=0)
    return np.unique(all_pts, axis=0)


def main() -> None:
    args = parse_args()

    normalized_dir = Path(args.normalized_dir)
    full_csv_dir = Path(args.full_csv_dir) if args.full_csv_dir else None
    full_ply_dir = Path(args.full_ply_dir) if args.full_ply_dir else None
    candidate_dir = Path(args.candidate_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if full_csv_dir is None and full_ply_dir is None:
        raise ValueError("Please provide --full-csv-dir or --full-ply-dir")

    candidate_files = sorted(p for p in candidate_dir.glob("*.csv") if p.name != "prepare_summary.csv")
    if not candidate_files:
        raise RuntimeError(f"No candidate csv found in {candidate_dir}")

    rows = []
    for i, cand_path in enumerate(candidate_files, start=1):
        stem = cand_path.stem
        mesh_path = normalized_dir / f"{stem}_normalized.obj"
        full_csv_path = full_csv_dir / f"{stem}.csv" if full_csv_dir is not None else None
        full_ply_path = full_ply_dir / f"{stem}.ply" if full_ply_dir is not None else None

        has_full_csv = full_csv_path is not None and full_csv_path.is_file()
        has_full_ply = full_ply_path is not None and full_ply_path.is_file()

        if not mesh_path.is_file() or (not has_full_csv and not has_full_ply):
            print(f"[WARN] skip {stem}: missing mesh/full csv")
            continue

        boundary_pts = extract_boundary_samples(mesh_path, edge_sample_step=args.edge_sample_step)
        if boundary_pts.shape[0] == 0:
            print(f"[WARN] skip {stem}: no boundary points extracted")
            continue

        tree = cKDTree(boundary_pts)

        cand_df = pd.read_csv(cand_path)
        cand_xyz = cand_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        cand_dist, _ = tree.query(cand_xyz, k=1, workers=-1)
        if args.write_distance:
            cand_df["distance"] = cand_dist.astype(np.float32)
            cand_df["label"] = (cand_df["distance"] <= float(args.threshold)).astype(np.int64)
        else:
            cand_df["label"] = (cand_dist <= float(args.threshold)).astype(np.int64)

        if has_full_csv:
            full_df = pd.read_csv(full_csv_path)
            full_xyz = full_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        else:
            pcd = o3d.io.read_point_cloud(str(full_ply_path))
            full_xyz = np.asarray(pcd.points, dtype=np.float64)

        full_dist, _ = tree.query(full_xyz, k=1, workers=-1)
        full_label = (full_dist <= float(args.threshold)).astype(np.int64)

        n_full = int(len(full_xyz))
        n_cand = int(len(cand_df))
        full_pos = int(full_label.sum())
        cand_pos = int(cand_df["label"].sum())
        pos_recall = float(cand_pos / full_pos) if full_pos > 0 else 1.0

        out_path = output_dir / cand_path.name
        cand_df.to_csv(out_path, index=False)

        rows.append(
            {
                "file": cand_path.name,
                "full_points": n_full,
                "candidate_points": n_cand,
                "full_pos": full_pos,
                "candidate_pos": cand_pos,
                "positive_recall": pos_recall,
                "candidate_ratio": float(n_cand / max(n_full, 1)),
            }
        )

        print(
            f"[{i}/{len(candidate_files)}] {stem}: cand={n_cand}, "
            f"pos={cand_pos}/{full_pos}, recall={pos_recall:.4f}"
        )

    if not rows:
        raise RuntimeError("No files processed successfully")

    summary_df = pd.DataFrame(rows)
    summary_path = output_dir / "boundary_label_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    weighted_recall = float(summary_df["candidate_pos"].sum() / max(summary_df["full_pos"].sum(), 1))
    print("=== SUMMARY ===")
    print(f"files: {len(summary_df)}")
    print(f"positive_recall_mean: {summary_df['positive_recall'].mean():.6f}")
    print(f"positive_recall_median: {summary_df['positive_recall'].median():.6f}")
    print(f"positive_recall_weighted: {weighted_recall:.6f}")
    print(f"summary_csv: {summary_path}")


if __name__ == "__main__":
    main()