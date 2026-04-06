import argparse
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split fused boundary points into loop components and export PLY files")
    p.add_argument("--input-dir", type=str, required=True, help="Directory containing *_fused.csv")
    p.add_argument("--output-dir", type=str, required=True, help="Directory to save loop PLY files")
    p.add_argument("--seed-thresh", type=float, default=0.90, help="High-confidence seed threshold on fused_score")
    p.add_argument("--expand-thresh", type=float, default=0.75, help="Expansion threshold on fused_score")
    p.add_argument("--knn-k", type=int, default=12, help="K for neighbor graph construction")
    p.add_argument(
        "--radius-scale",
        type=float,
        default=1.2,
        help="Scale times median k-NN distance to prune edges (larger => easier to connect)",
    )
    p.add_argument("--min-loop-points", type=int, default=30, help="Minimum number of points to keep a loop")
    p.add_argument(
        "--file-pattern",
        type=str,
        default="*_fused.csv",
        help="Glob pattern for input files",
    )
    return p.parse_args()


def save_ply(points: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in points:
            f.write(f"{x} {y} {z}\n")


def connected_components_with_radius(points: np.ndarray, k: int, radius_scale: float) -> list[np.ndarray]:
    n = len(points)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]

    qk = min(k + 1, n)
    nbrs = NearestNeighbors(n_neighbors=qk, algorithm="kd_tree")
    nbrs.fit(points)
    dists, inds = nbrs.kneighbors(points)

    # Use the k-th neighbor distance median as adaptive local radius baseline.
    kth = dists[:, -1]
    radius = float(np.median(kth) * max(radius_scale, 1e-6))

    adj = [[] for _ in range(n)]
    for i in range(n):
        for d, j in zip(dists[i, 1:], inds[i, 1:]):
            if d <= radius:
                adj[i].append(int(j))
                adj[int(j)].append(i)

    visited = np.zeros(n, dtype=np.bool_)
    comps: list[np.ndarray] = []
    for s in range(n):
        if visited[s]:
            continue
        q = deque([s])
        visited[s] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(np.asarray(comp, dtype=np.int64))

    return comps


def process_one(csv_path: Path, out_root: Path, args: argparse.Namespace) -> dict:
    df = pd.read_csv(csv_path)
    required = {"x", "y", "z", "fused_score"}
    if not required.issubset(df.columns):
        return {
            "file": csv_path.name,
            "status": "missing_columns",
            "total_points": len(df),
            "expand_points": 0,
            "seed_points": 0,
            "loops": 0,
            "kept_points": 0,
        }

    pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    score = df["fused_score"].to_numpy(dtype=np.float32)

    expand_mask = score >= float(args.expand_thresh)
    seed_mask = score >= float(args.seed_thresh)

    expand_idx = np.where(expand_mask)[0]
    seed_idx = np.where(seed_mask)[0]

    file_dir = out_root / csv_path.stem.replace("_fused", "")
    file_dir.mkdir(parents=True, exist_ok=True)

    if expand_idx.size == 0:
        return {
            "file": csv_path.name,
            "status": "no_expand_points",
            "total_points": len(df),
            "expand_points": 0,
            "seed_points": int(seed_idx.size),
            "loops": 0,
            "kept_points": 0,
        }

    expand_pts = pts[expand_idx]
    save_ply(expand_pts, file_dir / "expand_points.ply")

    comps_local = connected_components_with_radius(expand_pts, k=args.knn_k, radius_scale=args.radius_scale)

    kept = []
    loop_id = 0
    # map local expand index -> global index
    global_expand = expand_idx

    for comp_local in comps_local:
        comp_global = global_expand[comp_local]
        comp_seed = np.intersect1d(comp_global, seed_idx, assume_unique=False)
        if comp_seed.size == 0:
            continue
        if comp_global.size < int(args.min_loop_points):
            continue

        loop_pts = pts[comp_global]
        save_ply(loop_pts, file_dir / f"loop_{loop_id:03d}.ply")
        kept.append(comp_global)
        loop_id += 1

    if kept:
        kept_idx = np.concatenate(kept)
        kept_idx = np.unique(kept_idx)
        save_ply(pts[kept_idx], file_dir / "loops_merged.ply")
        out_df = df.iloc[kept_idx].copy()
        out_df.to_csv(file_dir / "loops_merged.csv", index=False)
        kept_points = int(kept_idx.size)
    else:
        kept_points = 0

    return {
        "file": csv_path.name,
        "status": "ok",
        "total_points": int(len(df)),
        "expand_points": int(expand_idx.size),
        "seed_points": int(seed_idx.size),
        "loops": int(loop_id),
        "kept_points": kept_points,
    }


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(in_dir.glob(args.file_pattern))
    if not csv_files:
        raise RuntimeError(f"No files matched pattern '{args.file_pattern}' in {in_dir}")

    rows = []
    for i, csv_path in enumerate(csv_files, start=1):
        row = process_one(csv_path, out_dir, args)
        rows.append(row)
        print(
            f"[{i}/{len(csv_files)}] {csv_path.name}: status={row['status']}, "
            f"expand={row['expand_points']}, seeds={row['seed_points']}, loops={row['loops']}, kept={row['kept_points']}"
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "loop_export_summary.csv"
    summary.to_csv(summary_path, index=False)

    ok = summary[summary["status"] == "ok"]
    print("=== LOOP EXPORT SUMMARY ===")
    print(f"files_total: {len(summary)}")
    print(f"files_ok: {len(ok)}")
    if len(ok) > 0:
        print(f"mean_loops_per_file: {ok['loops'].mean():.3f}")
        print(f"mean_kept_points_per_file: {ok['kept_points'].mean():.1f}")
        print(f"files_with_zero_loops: {(ok['loops'] == 0).sum()}")
    print(f"summary_csv: {summary_path}")


if __name__ == "__main__":
    main()
