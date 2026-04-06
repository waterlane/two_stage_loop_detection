from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from stage2.data import build_point_features, load_sample
from stage2.model import PointEmbeddingNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate clustering on an entire test set")
    p.add_argument("--test-files", type=Path, required=True, help="Path to test file manifest (.txt, one npz path per line)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eps", type=float, default=0.35)
    p.add_argument("--min-samples", type=int, default=20)
    p.add_argument(
        "--use-boundary-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use boundary_mask as candidate points for clustering (default: true)",
    )
    p.add_argument("--save-pred", action="store_true", help="Save per-sample clustering npz")
    p.add_argument("--pred-dir", type=Path, default=Path("outputs/cluster/testset"))
    p.add_argument("--summary-json", type=Path, default=Path("outputs/cluster/testset_summary.json"))
    p.add_argument("--detail-csv", type=Path, default=Path("outputs/cluster/testset_detail.csv"))
    p.add_argument(
        "--candidate-ply-dir",
        type=Path,
        default=None,
        help="Optional directory of external candidate ply files named <sample>.ply",
    )
    p.add_argument(
        "--candidate-match-tol",
        type=float,
        default=1e-5,
        help="Nearest-neighbor distance tolerance for mapping external candidate points to sample points",
    )
    return p.parse_args()


def purity_score(gt: np.ndarray, pred: np.ndarray) -> float:
    total = 0
    correct = 0
    for p in sorted(set(pred.tolist())):
        if p == -1:
            continue
        mask = pred == p
        if not np.any(mask):
            continue
        _, counts = np.unique(gt[mask], return_counts=True)
        correct += int(counts.max())
        total += int(mask.sum())
    return float(correct / total) if total > 0 else 0.0


def load_manifest(path: Path) -> list[Path]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    files = [Path(x.strip()) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not files:
        raise RuntimeError(f"empty manifest: {path}")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"manifest has missing files ({len(missing)}):\n{preview}")
    return files


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load checkpoint robustly across torch versions.

    Torch >=2.6 defaults to weights_only=True, which may fail for checkpoints
    containing non-tensor metadata. We attempt weights_only=False first and
    fall back for older versions.
    """
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_external_candidate_mask(
    sample_name: str,
    sample_points: np.ndarray,
    candidate_ply_dir: Path,
    match_tol: float,
) -> tuple[np.ndarray, float, int]:
    ply_path = candidate_ply_dir / f"{sample_name}.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"external candidate ply not found: {ply_path}")

    pcd = o3d.io.read_point_cloud(str(ply_path))
    ext_points = np.asarray(pcd.points, dtype=np.float64)
    mask = np.zeros((len(sample_points),), dtype=np.bool_)
    if ext_points.size == 0:
        return mask, 0.0, 0

    tree = cKDTree(sample_points.astype(np.float64))
    dist, idx = tree.query(ext_points, k=1, workers=-1)
    matched = idx[dist <= match_tol]
    if matched.size > 0:
        mask[np.unique(matched)] = True

    mapped_ratio = float(matched.size / len(ext_points))
    return mask, mapped_ratio, int(len(ext_points))


def main() -> None:
    args = parse_args()
    test_files = load_manifest(args.test_files)
    if args.candidate_ply_dir is not None and not args.candidate_ply_dir.is_dir():
        raise FileNotFoundError(f"candidate_ply_dir not found: {args.candidate_ply_dir}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt.get("config", {})
    model = PointEmbeddingNet(
        in_dim=4,
        embed_dim=int(cfg.get("embed_dim", 32)),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if args.save_pred:
        args.pred_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []

    with torch.inference_mode():
        for i, sample_path in enumerate(test_files, start=1):
            sample = load_sample(sample_path)
            if args.candidate_ply_dir is not None:
                candidate_mask, mapped_ratio, n_external = load_external_candidate_mask(
                    sample_name=sample.sample_name,
                    sample_points=sample.points,
                    candidate_ply_dir=args.candidate_ply_dir,
                    match_tol=args.candidate_match_tol,
                )
            else:
                candidate_mask = (
                    sample.boundary_mask
                    if args.use_boundary_mask or sample.boundary_mask.any()
                    else np.ones(len(sample.points), dtype=np.bool_)
                )
                mapped_ratio = 1.0
                n_external = int(np.sum(candidate_mask))

            candidate_idx = np.where(candidate_mask)[0]
            if len(candidate_idx) > 0:
                feats = build_point_features(sample.points[candidate_idx])
                emb = model(torch.from_numpy(feats).to(device)).cpu().numpy()
                pred = DBSCAN(eps=args.eps, min_samples=args.min_samples).fit_predict(emb)
            else:
                emb = np.empty((0, int(cfg.get("embed_dim", 32))), dtype=np.float32)
                pred = np.empty((0,), dtype=np.int64)

            full_labels = -np.ones((len(sample.points),), dtype=np.int64)
            full_labels[candidate_idx] = pred.astype(np.int64)

            gt_labels = sample.instance_label.astype(np.int64)
            valid = gt_labels >= 0
            gt = gt_labels[valid]
            pr = full_labels[valid]

            ari = adjusted_rand_score(gt, pr)
            nmi = normalized_mutual_info_score(gt, pr)
            pur = purity_score(gt, pr)
            cand_recall = float(np.mean(candidate_mask[valid])) if np.any(valid) else 0.0
            n_clusters = int(len(set(pred.tolist())) - (1 if -1 in pred else 0))

            row = {
                "sample": sample.sample_name,
                "ari": float(ari),
                "nmi": float(nmi),
                "purity": float(pur),
                "candidate_recall": float(cand_recall),
                "n_clusters": n_clusters,
                "n_candidates": int(len(candidate_idx)),
                "n_valid_gt": int(np.sum(valid)),
                "external_candidates": int(n_external),
                "external_mapped_ratio": float(mapped_ratio),
            }
            rows.append(row)

            if args.save_pred:
                out = args.pred_dir / f"{sample.sample_name}.npz"
                np.savez_compressed(
                    out,
                    points=sample.points.astype(np.float32),
                    candidate_mask=candidate_mask.astype(np.bool_),
                    pred_cluster=full_labels,
                    embedding=emb.astype(np.float32),
                    gt_instance=sample.instance_label.astype(np.int64),
                )

            print(
                f"[{i}/{len(test_files)}] {sample.sample_name} "
                f"ARI={ari:.4f} NMI={nmi:.4f} Purity={pur:.4f} CandRec={cand_recall:.4f} "
                f"Map={mapped_ratio:.3f}"
            )

    if not rows:
        raise RuntimeError("no test samples were evaluated")

    def mean(k: str) -> float:
        return float(np.mean([float(r[k]) for r in rows]))

    summary = {
        "evaluated_samples": len(rows),
        "ari_mean": mean("ari"),
        "nmi_mean": mean("nmi"),
        "purity_mean": mean("purity"),
        "candidate_recall_mean": mean("candidate_recall"),
        "external_mapped_ratio_mean": mean("external_mapped_ratio"),
        "eps": float(args.eps),
        "min_samples": int(args.min_samples),
        "use_boundary_mask": bool(args.use_boundary_mask),
        "candidate_ply_dir": str(args.candidate_ply_dir) if args.candidate_ply_dir is not None else None,
        "candidate_match_tol": float(args.candidate_match_tol),
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    args.detail_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.detail_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=== TEST SUMMARY ===")
    print(f"evaluated_samples: {summary['evaluated_samples']}")
    print(f"ARI_mean: {summary['ari_mean']:.6f}")
    print(f"NMI_mean: {summary['nmi_mean']:.6f}")
    print(f"Purity_mean: {summary['purity_mean']:.6f}")
    print(f"CandidateRecall_mean: {summary['candidate_recall_mean']:.6f}")
    print(f"ExternalMappedRatio_mean: {summary['external_mapped_ratio_mean']:.6f}")
    print(f"summary_json: {args.summary_json}")
    print(f"detail_csv: {args.detail_csv}")


if __name__ == "__main__":
    main()
