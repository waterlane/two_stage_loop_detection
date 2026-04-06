import argparse
from pathlib import Path

import pandas as pd

from coarse_boundary_utils import compute_centroid_offset_scores, select_top_indices


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare coarse boundary candidate CSVs")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory of original CSV files")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save candidate CSV files")
    parser.add_argument("--k", type=int, default=32, help="K for centroid-offset scoring")
    parser.add_argument("--select-ratio", type=float, default=0.05, help="Top ratio of coarse candidates to keep")
    parser.add_argument("--top-n", type=int, default=0, help="Optional fixed number of candidates to keep")
    parser.add_argument("--boundary-threshold", type=float, default=0.005, help="Ground-truth distance threshold for 0/1 labels")
    parser.add_argument("--include-self", action="store_true", help="Include query point in centroid computation")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {input_dir}")

    summary_rows = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        points = df[["x", "y", "z"]].to_numpy(dtype="float32")
        distance = df["distance"].to_numpy(dtype="float32")

        scores = compute_centroid_offset_scores(
            points,
            k=args.k,
            include_self=args.include_self,
        )
        selected_idx = select_top_indices(
            scores,
            select_ratio=args.select_ratio,
            top_n=args.top_n,
        )

        candidate_df = df.iloc[selected_idx].copy()
        candidate_df["coarse_score"] = scores[selected_idx]
        candidate_df["coarse_rank"] = range(len(candidate_df))
        candidate_df["label"] = (candidate_df["distance"] <= args.boundary_threshold).astype("int64")

        out_path = output_dir / csv_path.name
        candidate_df.to_csv(out_path, index=False)

        summary_rows.append(
            {
                "file": csv_path.name,
                "total_points": len(df),
                "candidate_points": len(candidate_df),
                "positive_labels": int(candidate_df["label"].sum()),
                "candidate_ratio": len(candidate_df) / max(len(df), 1),
            }
        )
        print(
            f"{csv_path.name}: total={len(df)}, candidates={len(candidate_df)}, "
            f"positives={int(candidate_df['label'].sum())}"
        )

    pd.DataFrame(summary_rows).to_csv(output_dir / "prepare_summary.csv", index=False)
    print(f"Saved candidate CSVs to {output_dir}")


if __name__ == "__main__":
    main()
