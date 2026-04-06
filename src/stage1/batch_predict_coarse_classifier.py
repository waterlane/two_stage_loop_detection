import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from coarse_candidate_dataset import CoarseCandidateDataset
from pointnetpp_binary import PointNet2CoarseBoundaryClassifier

def batch_predict(
    input_dir,
    output_dir,
    model_path="model_coarse_cls.pth",
    threshold=0.5,
    device="cpu",
    batch_size=1024,
    small_k=16,
    large_k=32,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(
        p for p in input_dir.glob("*.csv")
        if p.name != "prepare_summary.csv"
    )
    if not input_files:
        raise RuntimeError(f"No candidate CSV files found in {input_dir}")

    checkpoint = torch.load(model_path, map_location=device)
    model = PointNet2CoarseBoundaryClassifier()
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    summary_rows = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    labeled_files = 0
    def save_points_to_ply(points, ply_path):
        with open(ply_path, 'w') as f:
            f.write('ply\nformat ascii 1.0\nelement vertex {}\n'.format(len(points)))
            f.write('\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
            for pt in points:
                f.write(f"{pt[0]} {pt[1]} {pt[2]}\n")

    for csv_path in input_files:
        try:
            df = pd.read_csv(csv_path)
            # 检查x/y/z列
            if not all(col in df.columns for col in ["x", "y", "z"]):
                print(f"[WARN] {csv_path.name} 缺少x/y/z列，已跳过")
                continue
            dataset = CoarseCandidateDataset([csv_path], small_k=small_k, large_k=large_k)
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
            preds = []
            with torch.no_grad():
                for batch in loader:
                    logits = model(
                        batch["points"].to(device),
                        batch["patch_small"].to(device),
                        batch["patch_large"].to(device),
                        batch["coarse_score"].to(device),
                    )
                    prob = torch.sigmoid(logits).cpu().numpy().flatten()
                    preds.append(prob)
            pred_arr = np.concatenate(preds)
            df["pred_prob"] = pred_arr
            df["pred_label"] = (pred_arr >= threshold).astype(int)
            out_path = output_dir / f"{csv_path.stem}_pred.csv"
            df.to_csv(out_path, index=False)
            pos_count = int(df["pred_label"].sum())

            # 输出正样本点云到ply
            if pos_count > 0:
                pos_points = df.loc[df["pred_label"] == 1, ["x", "y", "z"]].to_numpy()
                ply_path = output_dir / f"{csv_path.stem}_pred_positive.ply"
                save_points_to_ply(pos_points, ply_path)

            # 计算precision和recall（需有label列）
            precision = recall = None
            if "label" in df.columns:
                tp = int(((df["pred_label"] == 1) & (df["label"] == 1)).sum())
                fp = int(((df["pred_label"] == 1) & (df["label"] == 0)).sum())
                fn = int(((df["pred_label"] == 0) & (df["label"] == 1)).sum())
                precision = tp / (tp + fp + 1e-8) if (tp + fp) > 0 else None
                recall = tp / (tp + fn + 1e-8) if (tp + fn) > 0 else None
                total_tp += tp
                total_fp += fp
                total_fn += fn
                labeled_files += 1
            summary_rows.append({
                "file": csv_path.name,
                "total": len(df),
                "pred_positive": pos_count,
                "out_csv": str(out_path),
                "tp": tp if "label" in df.columns else None,
                "fp": fp if "label" in df.columns else None,
                "fn": fn if "label" in df.columns else None,
                "precision": precision,
                "recall": recall,
            })
            msg = f"{csv_path.name}: total={len(df)}, pred_positive={pos_count}, out={out_path.name}"
            if pos_count > 0:
                msg += f", ply={ply_path.name}"
            if precision is not None and recall is not None:
                msg += f", precision={precision:.4f}, recall={recall:.4f}"
            print(msg)
        except Exception as e:
            print(f"[ERROR] 处理{csv_path.name}时出错: {e}")

    summary_csv = output_dir / "batch_predict_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print(f"Batch prediction finished. Summary saved to {summary_csv}")

    if labeled_files > 0:
        micro_precision = total_tp / (total_tp + total_fp + 1e-8)
        micro_recall = total_tp / (total_tp + total_fn + 1e-8)
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8)

        df_summary = pd.DataFrame(summary_rows)
        macro_precision = float(df_summary["precision"].dropna().mean())
        macro_recall = float(df_summary["recall"].dropna().mean())
        macro_f1 = 2 * macro_precision * macro_recall / (macro_precision + macro_recall + 1e-8)

        metrics = {
            "evaluated_files": int(labeled_files),
            "threshold": float(threshold),
            "micro": {
                "precision": float(micro_precision),
                "recall": float(micro_recall),
                "f1": float(micro_f1),
                "tp": int(total_tp),
                "fp": int(total_fp),
                "fn": int(total_fn),
            },
            "macro": {
                "precision": float(macro_precision),
                "recall": float(macro_recall),
                "f1": float(macro_f1),
            },
            "summary_csv": str(summary_csv),
        }
        metrics_json = output_dir / "batch_predict_metrics.json"
        metrics_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Metrics saved to {metrics_json}")
        print(
            "Overall micro: "
            f"P={micro_precision:.4f}, R={micro_recall:.4f}, F1={micro_f1:.4f}, "
            f"TP={total_tp}, FP={total_fp}, FN={total_fn}"
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量对 coarse boundary 候选csv进行预测")
    parser.add_argument("--input-dir", type=str, required=True, help="输入候选csv文件夹")
    parser.add_argument("--output-dir", type=str, required=True, help="输出预测结果文件夹")
    parser.add_argument("--model-path", type=str, default="model_coarse_cls.pth", help="模型路径")
    parser.add_argument("--threshold", type=float, default=0.5, help="正样本概率阈值")
    parser.add_argument("--device", type=str, default="cpu", help="推理设备")
    parser.add_argument("--batch-size", type=int, default=1024, help="推理batch大小")
    parser.add_argument("--small-k", type=int, default=16, help="小邻域k")
    parser.add_argument("--large-k", type=int, default=32, help="大邻域k")
    args = parser.parse_args()

    batch_predict(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        threshold=args.threshold,
        device=args.device,
        batch_size=args.batch_size,
        small_k=args.small_k,
        large_k=args.large_k,
    )
