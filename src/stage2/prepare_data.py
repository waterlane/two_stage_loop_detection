from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare loop-instance embedding training data")
    p.add_argument(
        "--mesh",
        type=Path,
        default=None,
        help="Input surface point cloud path (legacy name, same as --surface)",
    )
    p.add_argument(
        "--surface",
        type=Path,
        default=None,
        help="Input surface point cloud (.ply). No mesh topology is required.",
    )
    p.add_argument("--loops-dir", type=Path, default=Path("loops"), help="Directory containing loop_*.ply files")
    p.add_argument("--loops-pattern", type=str, default="loop_*.ply", help="Glob pattern for loop files")
    p.add_argument("--radius", type=float, default=0.005, help="Assignment radius from loop points to mesh points")
    p.add_argument("--output", type=Path, default=Path("data/processed/sample.npz"), help="Output .npz path")
    p.add_argument("--save-legacy", action="store_true", help="Also save legacy .npy trio")
    return p.parse_args()


def load_points(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"invalid point cloud: {path}")
    return pts


def build_sample(mesh_path: Path, loops_dir: Path, loops_pattern: str, radius: float) -> dict[str, np.ndarray]:
    points = load_points(mesh_path)
    boundary_mask = np.zeros((len(points),), dtype=np.bool_)
    instance_label = -np.ones((len(points),), dtype=np.int64)

    loop_files = sorted([Path(p) for p in glob.glob(str(loops_dir / loops_pattern))])
    if not loop_files:
        raise FileNotFoundError(f"no loop files found in {loops_dir} with pattern {loops_pattern}")

    nn = NearestNeighbors(n_neighbors=1).fit(points)
    loop_names: list[str] = []
    for loop_id, loop_path in enumerate(loop_files):
        loop_pts = load_points(loop_path)
        dists, idx = nn.kneighbors(loop_pts)
        dists = dists.reshape(-1)
        idx = idx.reshape(-1)
        valid = dists < radius
        mapped = idx[valid]
        boundary_mask[mapped] = True
        instance_label[mapped] = loop_id
        loop_names.append(loop_path.name)

    return {
        "points": points.astype(np.float32),
        "boundary_mask": boundary_mask.astype(np.bool_),
        "instance_label": instance_label.astype(np.int64),
        "loop_names": np.array(loop_names, dtype=object),
        "radius": np.array(radius, dtype=np.float32),
    }


def save_sample(sample: dict[str, np.ndarray], output: Path, save_legacy: bool = False) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **sample)
    if save_legacy:
        legacy_dir = output.with_suffix("")
        legacy_dir.mkdir(parents=True, exist_ok=True)
        np.save(legacy_dir / "points.npy", sample["points"])
        np.save(legacy_dir / "boundary_mask.npy", sample["boundary_mask"])
        np.save(legacy_dir / "instance_label.npy", sample["instance_label"])


def main() -> None:
    args = parse_args()
    surface = args.surface if args.surface is not None else args.mesh
    if surface is None:
        raise ValueError("Please provide --surface (or legacy --mesh)")

    sample = build_sample(surface, args.loops_dir, args.loops_pattern, args.radius)
    save_sample(sample, args.output, save_legacy=args.save_legacy)
    print(f"saved: {args.output}")
    print(f"boundary points: {int(sample['boundary_mask'].sum())}")
    print(f"instances: {len(set(sample['instance_label'][sample['instance_label'] >= 0].tolist()))}")


if __name__ == "__main__":
    main()
