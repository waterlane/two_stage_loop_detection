from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from sklearn.cluster import DBSCAN

from stage2.data import build_point_features, load_sample
from stage2.model import PointEmbeddingNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cluster loop embeddings into instances")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eps", type=float, default=0.35)
    p.add_argument("--min-samples", type=int, default=20)
    p.add_argument("--use-boundary-mask", action="store_true", help="Only cluster boundary_mask points")
    p.add_argument("--output-ply", action="store_true")
    return p.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def main() -> None:
    args = parse_args()
    sample = load_sample(args.sample)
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

    candidate_mask = sample.boundary_mask if args.use_boundary_mask or sample.boundary_mask.any() else np.ones(len(sample.points), dtype=np.bool_)
    candidate_idx = np.where(candidate_mask)[0]
    feats = build_point_features(sample.points[candidate_idx])

    with torch.inference_mode():
        emb = model(torch.from_numpy(feats).to(device)).cpu().numpy()

    pred = DBSCAN(eps=args.eps, min_samples=args.min_samples).fit_predict(emb)
    full_labels = -np.ones((len(sample.points),), dtype=np.int64)
    full_labels[candidate_idx] = pred.astype(np.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        points=sample.points.astype(np.float32),
        candidate_mask=candidate_mask.astype(np.bool_),
        pred_cluster=full_labels,
        embedding=emb.astype(np.float32),
        gt_instance=sample.instance_label.astype(np.int64),
    )

    if args.output_ply:
        colors = np.zeros((len(sample.points), 3), dtype=np.float64)
        uniq = sorted(set(full_labels.tolist()))
        rng = np.random.default_rng(0)
        lut = {u: rng.random(3) for u in uniq}
        for i, lb in enumerate(full_labels):
            colors[i] = lut[int(lb)]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(sample.points.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(str(args.output.with_suffix(".ply")), pcd, write_ascii=True)

    print(f"saved: {args.output}")
    print(f"candidate points: {len(candidate_idx)}")
    print(f"pred clusters: {len(set(pred.tolist())) - (1 if -1 in pred else 0)}")


if __name__ == "__main__":
    main()
