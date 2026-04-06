from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build stage-2 training dataset from stage-1 predicted candidates")
    p.add_argument("--source-npz-dir", type=Path, required=True, help="Directory of source .npz samples (semantic names)")
    p.add_argument("--stage1-pred-dir", type=Path, required=True, help="Directory of stage-1 predicted PLYs named <numeric>_pred_positive.ply")
    p.add_argument("--csv-to-semantic-json", type=Path, required=True, help="Mapping JSON from numeric csv to semantic sample names")
    p.add_argument("--stage1-train-dir", type=Path, required=True, help="Directory of stage-1 train csv split (numeric names)")
    p.add_argument("--stage1-test-dir", type=Path, required=True, help="Directory of stage-1 test csv split (numeric names)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output root directory for rebuilt stage-2 dataset")
    p.add_argument("--match-tol", type=float, default=1e-5, help="NN match tolerance for mapping predicted PLY points to npz points")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio sampled from mapped train split")
    p.add_argument("--seed", type=int, default=42, help="Random seed for train/val split")
    return p.parse_args()


def load_mapping(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        items = data["items"]
        get_num = lambda it: Path(it["csv_file"]).stem
        get_sem = lambda it: Path(it["matched_pcd"]).stem
    elif isinstance(data, list):
        items = data
        # Compatible with quick_match_report format.
        get_num = lambda it: Path(it["source"]).stem
        get_sem = lambda it: Path(it["target"]).stem
    else:
        raise RuntimeError(f"Unsupported mapping JSON format: {path}")

    mapping: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for it in items:
        num = get_num(it)
        sem = get_sem(it)
        if num in mapping and mapping[num] != sem:
            raise RuntimeError(f"Numeric key maps to multiple semantics: {num} -> {mapping[num]} / {sem}")
        if sem in reverse and reverse[sem] != num:
            raise RuntimeError(f"Semantic key maps to multiple numerics: {sem} -> {reverse[sem]} / {num}")
        mapping[num] = sem
        reverse[sem] = num
    return mapping


def load_ply_points(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.zeros((0, 3), dtype=np.float64)
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float64)
    return pts


def map_pred_mask(sample_points: np.ndarray, pred_points: np.ndarray, tol: float) -> np.ndarray:
    mask = np.zeros((len(sample_points),), dtype=np.bool_)
    if len(sample_points) == 0 or len(pred_points) == 0:
        return mask
    tree = cKDTree(sample_points.astype(np.float64))
    dist, idx = tree.query(pred_points.astype(np.float64), k=1, workers=-1)
    matched = idx[dist <= tol]
    if matched.size > 0:
        mask[np.unique(matched)] = True
    return mask


def read_split_numeric_stems(split_dir: Path) -> list[str]:
    stems = sorted({p.stem for p in split_dir.glob("*.csv") if p.name.endswith(".csv")})
    if not stems:
        raise RuntimeError(f"No csv files found in split dir: {split_dir}")
    return stems


def write_manifest(path: Path, items: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{p}\n" for p in items), encoding="utf-8")


def main() -> None:
    args = parse_args()

    if not args.source_npz_dir.is_dir():
        raise FileNotFoundError(f"source-npz-dir not found: {args.source_npz_dir}")
    if not args.stage1_pred_dir.is_dir():
        raise FileNotFoundError(f"stage1-pred-dir not found: {args.stage1_pred_dir}")

    mapping = load_mapping(args.csv_to_semantic_json)

    out_processed = args.output_dir / "processed"
    out_processed.mkdir(parents=True, exist_ok=True)

    source_npz = sorted(args.source_npz_dir.glob("*.npz"))
    if not source_npz:
        raise RuntimeError(f"No npz files under {args.source_npz_dir}")

    rebuilt = 0
    missing_map = []
    missing_pred = []
    rows = []

    for npz_path in source_npz:
        sem = npz_path.stem
        num = None
        for k, v in mapping.items():
            if v == sem:
                num = k
                break
        if num is None:
            missing_map.append(sem)
            continue

        pred_ply = args.stage1_pred_dir / f"{num}_pred_positive.ply"
        if not pred_ply.is_file():
            missing_pred.append(num)

        with np.load(npz_path, allow_pickle=True) as d:
            payload = {k: d[k] for k in d.files}

        if "points" in payload:
            points = payload["points"].astype(np.float32)
        elif "xyz" in payload:
            points = payload["xyz"].astype(np.float32)
        else:
            raise KeyError(f"{npz_path} missing points/xyz")

        if "instance_label" in payload:
            instance_label = payload["instance_label"].astype(np.int64)
        elif "loop_labels" in payload:
            instance_label = payload["loop_labels"].astype(np.int64)
        else:
            raise KeyError(f"{npz_path} missing instance_label/loop_labels")

        pred_points = load_ply_points(pred_ply)
        new_mask = map_pred_mask(points, pred_points, tol=float(args.match_tol))
        payload["boundary_mask"] = new_mask.astype(np.bool_)

        out_npz = out_processed / npz_path.name
        np.savez_compressed(out_npz, **payload)

        valid = instance_label >= 0
        tp = int(np.sum(new_mask & valid))
        pred_cnt = int(np.sum(new_mask))
        gt_cnt = int(np.sum(valid))
        prec = float(tp / pred_cnt) if pred_cnt > 0 else 0.0
        rec = float(tp / gt_cnt) if gt_cnt > 0 else 0.0
        rows.append(
            {
                "sample": sem,
                "numeric": num,
                "pred_points": pred_cnt,
                "gt_boundary_points": gt_cnt,
                "tp_like": tp,
                "precision_like": prec,
                "recall_like": rec,
            }
        )
        rebuilt += 1

    if missing_map:
        print(f"[WARN] {len(missing_map)} semantic npz missing mapping, skipped")
    if missing_pred:
        print(f"[WARN] {len(missing_pred)} numeric predictions missing; corresponding masks may be empty")

    train_num = read_split_numeric_stems(args.stage1_train_dir)
    test_num = read_split_numeric_stems(args.stage1_test_dir)

    # Map first-step numeric split into semantic split.
    to_sem = mapping
    train_sem = sorted({to_sem[n] for n in train_num if n in to_sem})
    test_sem = sorted({to_sem[n] for n in test_num if n in to_sem})

    overlap = set(train_sem) & set(test_sem)
    if overlap:
        raise RuntimeError(f"Mapped train/test overlap detected: {len(overlap)}")

    rng = np.random.default_rng(args.seed)
    train_sem_arr = np.array(train_sem, dtype=object)
    rng.shuffle(train_sem_arr)
    val_count = int(np.ceil(len(train_sem_arr) * float(args.val_ratio)))
    val_count = max(1, min(val_count, max(len(train_sem_arr) - 1, 1)))
    val_sem = sorted(train_sem_arr[:val_count].tolist())
    train_sem_final = sorted(train_sem_arr[val_count:].tolist())

    # Write manifests (absolute npz paths).
    split_root = args.output_dir / "splits_from_stage1"
    train_files = [out_processed / f"{s}.npz" for s in train_sem_final]
    val_files = [out_processed / f"{s}.npz" for s in val_sem]
    test_files = [out_processed / f"{s}.npz" for s in test_sem]

    write_manifest(split_root / "train_files.txt", train_files)
    write_manifest(split_root / "val_files.txt", val_files)
    write_manifest(split_root / "test_files.txt", test_files)
    write_manifest(split_root / "train_names.txt", [Path(s) for s in train_sem_final])
    write_manifest(split_root / "val_names.txt", [Path(s) for s in val_sem])
    write_manifest(split_root / "test_names.txt", [Path(s) for s in test_sem])

    # Save summary report.
    import pandas as pd

    summary_csv = args.output_dir / "stage1_boundarymask_summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    report = {
        "rebuilt_npz": rebuilt,
        "source_npz": len(source_npz),
        "missing_mapping": len(missing_map),
        "missing_stage1_prediction": len(missing_pred),
        "split_counts": {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        },
        "stage1_split_counts_numeric": {
            "train": len(train_num),
            "test": len(test_num),
        },
        "summary_csv": str(summary_csv),
        "split_root": str(split_root),
        "match_tol": float(args.match_tol),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Rebuilt stage-2 dataset from stage-1 candidates")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
