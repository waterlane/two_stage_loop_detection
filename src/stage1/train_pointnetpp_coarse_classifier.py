import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from coarse_candidate_dataset import CoarseCandidateDataset
from pointnetpp_binary import PointNet2CoarseBoundaryClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train PointNet++ coarse-boundary classifier")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory of prepared coarse candidate CSVs")
    parser.add_argument("--output", type=str, default="model_coarse_cls.pth", help="Path to save trained model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--eval-threshold",
        type=float,
        default=0.5,
        help="Decision threshold used to compute precision/recall/F1 during eval",
    )
    parser.add_argument(
        "--best-metric",
        type=str,
        default="f1",
        choices=["f1", "recall", "precision"],
        help="Metric used to select and save the best checkpoint",
    )
    parser.add_argument("--small-k", type=int, default=16)
    parser.add_argument("--large-k", type=int, default=32)
    parser.add_argument(
        "--train-max-points-per-file",
        type=int,
        default=0,
        help="Optional cap of points per train CSV before KNN precompute (0 means keep all)",
    )
    parser.add_argument(
        "--test-max-points-per-file",
        type=int,
        default=0,
        help="Optional cap of points per test CSV before KNN precompute (0 means keep all)",
    )
    parser.add_argument("--dataset-sample-seed", type=int, default=42)
    parser.add_argument(
        "--gpu-knn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use GPU (torch.cdist) for KNN precompute in dataset init",
    )
    parser.add_argument(
        "--gpu-knn-chunk-size",
        type=int,
        default=1024,
        help="Chunk size for GPU KNN cdist queries",
    )
    parser.add_argument(
        "--knn-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show chunk-level KNN progress heartbeats during dataset precompute",
    )
    parser.add_argument(
        "--knn-progress-interval-sec",
        type=float,
        default=5.0,
        help="Minimum interval in seconds between KNN heartbeat prints",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fixed-test-dir",
        type=str,
        default="",
        help="Optional directory whose CSV filenames define the test split",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default="",
        help="Optional directory to save train/test file lists",
    )
    parser.add_argument(
        "--export-test-dir",
        type=str,
        default="",
        help="Optional directory to export candidate test CSVs with 0/1 labels",
    )
    parser.add_argument(
        "--resume", type=str, default="", help="可选，指定已有pth文件继续训练"
    )
    parser.add_argument(
        "--resume-args", action="store_true", help="加载pth文件中的训练参数（如k、batch等）"
    )
    return parser.parse_args()


def split_by_fixed_test_dir(csv_files, fixed_test_dir: str):
    test_dir = Path(fixed_test_dir)
    if not test_dir.is_dir():
        raise RuntimeError(f"fixed test dir not found: {test_dir}")

    test_names = {
        p.name
        for p in test_dir.glob("*.csv")
        if p.name not in {"prepare_summary.csv", "boundary_label_summary.csv", "test_export_summary.csv"}
    }
    if not test_names:
        raise RuntimeError(f"no CSV files found in fixed test dir: {test_dir}")

    test_files = [p for p in csv_files if p.name in test_names]
    train_files = [p for p in csv_files if p.name not in test_names]

    if not test_files:
        raise RuntimeError("fixed test split matched 0 files; please check naming consistency")
    if not train_files:
        raise RuntimeError("fixed test split consumed all files; no train files left")

    missing = sorted(test_names - {p.name for p in csv_files})
    if missing:
        print(f"[WARN] {len(missing)} fixed-test names not found in data-dir")

    return train_files, test_files


def compute_metrics(logits, labels, threshold=0.5):
    prob = torch.sigmoid(logits)
    pred = prob >= float(threshold)
    target = labels >= 0.5
    tp = torch.logical_and(pred, target).sum().item()
    fp = torch.logical_and(pred, ~target).sum().item()
    fn = torch.logical_and(~pred, target).sum().item()
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return precision, recall, f1, tp, fp, fn


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            logits = model(
                batch["points"].to(device),
                batch["patch_small"].to(device),
                batch["patch_large"].to(device),
                batch["coarse_score"].to(device),
            )
            logits_all.append(logits.cpu())
            labels_all.append(batch["label"])
    if not logits_all:
        return None
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    precision, recall, f1, tp, fp, fn = compute_metrics(logits, labels, threshold=threshold)
    return {
        "loss": float(loss.item()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def export_split_files(train_files, test_files, split_dir):
    split_path = Path(split_dir)
    split_path.mkdir(parents=True, exist_ok=True)

    train_manifest = split_path / "train_files.txt"
    test_manifest = split_path / "test_files.txt"

    train_manifest.write_text(
        "".join(f"{path}\n" for path in train_files),
        encoding="utf-8",
    )
    test_manifest.write_text(
        "".join(f"{path}\n" for path in test_files),
        encoding="utf-8",
    )
    print(f"Saved train split to {train_manifest}")
    print(f"Saved test split to {test_manifest}")


def export_test_candidates(test_files, export_dir):
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for csv_file in test_files:
        df = pd.read_csv(csv_file)
        out_path = export_path / csv_file.name
        df.to_csv(out_path, index=False)
        summary_rows.append(
            {
                "file": csv_file.name,
                "candidate_points": len(df),
                "positive_labels": int(df["label"].sum()) if "label" in df.columns else None,
            }
        )

    pd.DataFrame(summary_rows).to_csv(export_path / "test_export_summary.csv", index=False)
    print(f"Exported labeled candidate test CSVs to {export_path}")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


    # ========== 支持resume和参数选择 ==========
    resume_args = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if args.resume_args and "train_args" in checkpoint:
            # 用pth里的参数覆盖当前参数
            resume_args = checkpoint["train_args"]
            print("[INFO] 使用pth文件中的训练参数:", resume_args)
            for k, v in resume_args.items():
                setattr(args, k, v)

    data_dir = Path(args.data_dir)
    skip_names = {"prepare_summary.csv", "boundary_label_summary.csv", "test_export_summary.csv"}
    csv_files = sorted(
        p for p in data_dir.glob("*.csv")
        if p.name not in skip_names
    )
    if not csv_files:
        raise RuntimeError(f"No prepared candidate CSV files found in {data_dir}")

    if args.fixed_test_dir:
        train_files, test_files = split_by_fixed_test_dir(csv_files, args.fixed_test_dir)
    else:
        random.shuffle(csv_files)
        split_idx = max(1, int(len(csv_files) * args.train_ratio))
        train_files = csv_files[:split_idx]
        test_files = csv_files[split_idx:] if split_idx < len(csv_files) else csv_files[-1:]

    print(f"Split sizes: train={len(train_files)}, test={len(test_files)}")

    if args.split_dir:
        export_split_files(train_files, test_files, args.split_dir)
    if args.export_test_dir:
        export_test_candidates(test_files, args.export_test_dir)

    print("[Stage] Building train dataset (CSV load + KNN precompute)...")
    train_dataset = CoarseCandidateDataset(
        train_files,
        small_k=args.small_k,
        large_k=args.large_k,
        max_points_per_file=args.train_max_points_per_file,
        sample_seed=args.dataset_sample_seed,
        use_gpu_knn=args.gpu_knn,
        gpu_knn_chunk_size=args.gpu_knn_chunk_size,
        show_knn_progress=args.knn_progress,
        knn_progress_interval_sec=args.knn_progress_interval_sec,
    )
    print("[Stage] Building test dataset (CSV load + KNN precompute)...")
    test_dataset = CoarseCandidateDataset(
        test_files,
        small_k=args.small_k,
        large_k=args.large_k,
        max_points_per_file=args.test_max_points_per_file,
        sample_seed=args.dataset_sample_seed + 100000,
        use_gpu_knn=args.gpu_knn,
        gpu_knn_chunk_size=args.gpu_knn_chunk_size,
        show_knn_progress=args.knn_progress,
        knn_progress_interval_sec=args.knn_progress_interval_sec,
    )
    print(
        f"[Stage] Dataset ready: train_points={len(train_dataset)}, test_points={len(test_dataset)}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PointNet2CoarseBoundaryClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 如果resume，加载权重
    if args.resume:
        print(f"[INFO] 从{args.resume}加载模型参数...")
        model.load_state_dict(checkpoint["model_state_dict"])
        print("[INFO] resume加载完成")

    # Candidate labels are typically imbalanced; up-weight positives.
    labels_np = np.concatenate(train_dataset.labels) if train_dataset.labels else np.zeros((0,), dtype=np.float32)
    pos_count = float(labels_np.sum())
    neg_count = float(len(labels_np) - pos_count)
    pos_weight = torch.tensor([max(neg_count / max(pos_count, 1.0), 1.0)], device=device)

    best_score = -1.0
    best_state = model.state_dict()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            logits = model(
                batch["points"].to(device),
                batch["patch_small"].to(device),
                batch["patch_large"].to(device),
                batch["coarse_score"].to(device),
            )
            labels = batch["label"].to(device)
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        train_metrics = evaluate(model, train_loader, device, threshold=args.eval_threshold)
        test_metrics = evaluate(model, test_loader, device, threshold=args.eval_threshold)
        print(
            f"Epoch {epoch + 1}/{args.epochs}, train_loss={running_loss / max(len(train_loader),1):.4f}, "
            f"train_f1={train_metrics['f1']:.4f}, test_f1={test_metrics['f1']:.4f}, "
            f"test_P={test_metrics['precision']:.4f}, test_R={test_metrics['recall']:.4f}, "
            f"best_metric={args.best_metric}, threshold={args.eval_threshold:.2f}"
        )

        score = float(test_metrics[args.best_metric])
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 保存时同时保存训练参数
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_state,
            "model_type": "pointnet2_coarse_binary",
            "small_k": args.small_k,
            "large_k": args.large_k,
            "train_args": {k: getattr(args, k) for k in vars(args) if not k.startswith('_')},
        },
        output_path,
    )
    print(f"Saved model to {output_path}, best_test_{args.best_metric}={best_score:.4f}")


if __name__ == "__main__":
    main()
