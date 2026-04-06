import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export output_pcd ply files into a CSV dataset folder")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing .ply point clouds")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save exported .csv files")
    parser.add_argument(
        "--copy-ply",
        action="store_true",
        help="Also copy the original ply files into the output directory",
    )
    parser.add_argument(
        "--write-manifest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write an all_files.txt manifest with the exported CSV paths",
    )
    return parser.parse_args()


def export_one(ply_path: Path, output_dir: Path, copy_ply: bool) -> tuple[Path, int]:
    pcd = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(pcd.points, dtype=np.float32)
    normals = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else np.zeros_like(points, dtype=np.float32)

    if normals.shape != points.shape:
        normals = np.zeros_like(points, dtype=np.float32)

    df = pd.DataFrame(
        {
            "x": points[:, 0],
            "y": points[:, 1],
            "z": points[:, 2],
            "nx": normals[:, 0],
            "ny": normals[:, 1],
            "nz": normals[:, 2],
        }
    )

    out_csv = output_dir / f"{ply_path.stem}.csv"
    df.to_csv(out_csv, index=False)

    if copy_ply:
        out_ply = output_dir / ply_path.name
        if not out_ply.exists():
            out_ply.write_bytes(ply_path.read_bytes())

    return out_csv, len(df)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ply_files = sorted(input_dir.glob("*.ply"))
    if not ply_files:
        raise RuntimeError(f"No .ply files found in {input_dir}")

    rows = []
    manifest_lines = []
    for ply_path in ply_files:
        out_csv, n_points = export_one(ply_path, output_dir, args.copy_ply)
        rows.append({"file": ply_path.name, "csv": out_csv.name, "points": n_points})
        manifest_lines.append(str(out_csv.resolve()))
        print(f"{ply_path.name}: {n_points} points -> {out_csv.name}")

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "export_summary.csv", index=False)

    if args.write_manifest:
        (output_dir / "all_files.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print(f"Saved {len(rows)} CSV files to {output_dir}")


if __name__ == "__main__":
    main()