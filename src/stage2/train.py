from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from stage2.data import build_point_features, list_sample_files, load_sample, sample_boundary_points
from stage2.losses import discriminative_loss
from stage2.model import PointEmbeddingNet


class EmbeddingSampleDataset(Dataset):
    def __init__(self, files: list[Path]):
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        sample = load_sample(self.files[idx])
        return {
            "points": sample.points,
            "boundary_mask": sample.boundary_mask,
            "instance_label": sample.instance_label,
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train point embeddings for loop clustering")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--train-files", type=Path, default=None, help="Path to train file manifest (.txt, one npz path per line)")
    p.add_argument("--val-files", type=Path, default=None, help="Path to val file manifest (.txt, one npz path per line)")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/embedding"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-points", type=int, default=2048)
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-size", type=int, default=1024, help="Forward chunk size for memory saving")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--amp", action="store_true", help="Enable automatic mixed precision on CUDA")
    p.add_argument(
        "--noise-fn-rate",
        type=float,
        default=0.0,
        help="Drop rate of true boundary candidates during sampling (simulate false negatives)",
    )
    p.add_argument(
        "--noise-fp-rate",
        type=float,
        default=0.0,
        help="Injected background ratio relative to candidate boundary count (simulate false positives)",
    )
    p.add_argument(
        "--noise-sample-ratio",
        type=float,
        default=0.0,
        help="Target ratio of noisy points in each sampled batch (labels=-1, ignored by embedding loss)",
    )
    p.add_argument(
        "--use-boundary-mask-fp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Treat boundary_mask points with instance_label < 0 as explicit FP noise candidates",
    )
    return p.parse_args()


def _load_manifest(path: Path) -> list[Path]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    files = [Path(x.strip()) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not files:
        raise RuntimeError(f"manifest is empty: {path}")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"manifest contains missing files ({len(missing)}):\n{preview}")
    return files


def _prepare_tensor_batch(
    sample: dict[str, np.ndarray],
    num_points: int,
    seed: int,
    noise_fn_rate: float,
    noise_fp_rate: float,
    noise_sample_ratio: float,
    use_boundary_mask_fp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    points, labels = sample_boundary_points(
        sample["points"],
        sample["boundary_mask"],
        sample["instance_label"],
        num_points=num_points,
        noise_fn_rate=noise_fn_rate,
        noise_fp_rate=noise_fp_rate,
        noise_sample_ratio=noise_sample_ratio,
        use_boundary_mask_fp=use_boundary_mask_fp,
        seed=seed,
    )
    if points.shape[0] == 0:
        return torch.empty((0, 4), dtype=torch.float32), torch.empty((0,), dtype=torch.long)
    feats = build_point_features(points)
    return torch.from_numpy(feats), torch.from_numpy(labels.astype(np.int64))


def _forward_in_chunks(model, feats: torch.Tensor, chunk_size: int) -> torch.Tensor:
    if chunk_size <= 0 or feats.shape[0] <= chunk_size:
        return model(feats)
    outs = []
    for s in range(0, feats.shape[0], chunk_size):
        outs.append(model(feats[s : s + chunk_size]))
    return torch.cat(outs, dim=0)


def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    num_points: int,
    chunk_size: int,
    grad_accum: int,
    use_amp: bool,
    train: bool,
    seed: int,
    noise_fn_rate: float,
    noise_fp_rate: float,
    noise_sample_ratio: float,
    use_boundary_mask_fp: bool,
) -> float:
    model.train(train)
    losses = []
    iterator = tqdm(loader, desc="train" if train else "val", leave=False)
    if train:
        optimizer.zero_grad(set_to_none=True)

    for step, sample in enumerate(iterator):
        points = np.asarray(sample["points"])
        boundary_mask = np.asarray(sample["boundary_mask"]).astype(np.bool_)
        instance_label = np.asarray(sample["instance_label"]).astype(np.int64)

        feats, labels = _prepare_tensor_batch(
            {"points": points, "boundary_mask": boundary_mask, "instance_label": instance_label},
            num_points=num_points,
            seed=seed + step,
            noise_fn_rate=noise_fn_rate,
            noise_fp_rate=noise_fp_rate,
            noise_sample_ratio=noise_sample_ratio,
            use_boundary_mask_fp=use_boundary_mask_fp,
        )
        if feats.numel() == 0:
            continue

        feats = feats.to(device)
        labels = labels.to(device)

        with torch.cuda.amp.autocast(enabled=use_amp):
            emb = _forward_in_chunks(model, feats, chunk_size=chunk_size)
            loss = discriminative_loss(emb, labels)

        if train:
            loss_scaled = loss / max(1, grad_accum)
            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if ((step + 1) % max(1, grad_accum) == 0) or (step + 1 == len(loader)):
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        losses.append(float(loss.detach().cpu()))
        iterator.set_postfix(loss=f"{losses[-1]:.4f}")

    return float(np.mean(losses)) if losses else float("inf")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    if args.train_files is not None or args.val_files is not None:
        if args.train_files is None or args.val_files is None:
            raise ValueError("Please provide both --train-files and --val-files, or provide neither")
        train_files = _load_manifest(args.train_files)
        val_files = _load_manifest(args.val_files)
    else:
        files = list_sample_files(args.data_dir)
        if len(files) < 2:
            raise RuntimeError("need at least two samples under data-dir")

        rng = np.random.default_rng(args.seed)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        split = max(1, int(len(files) * 0.8))
        train_files = [files[i] for i in idx[:split].tolist()]
        val_files = [files[i] for i in idx[split:].tolist()]

    train_loader = DataLoader(
        EmbeddingSampleDataset(train_files),
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda batch: batch[0],
    )
    val_loader = DataLoader(
        EmbeddingSampleDataset(val_files),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: batch[0],
    )

    model = PointEmbeddingNet(in_dim=4, embed_dim=args.embed_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best.pt"
    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            args.num_points,
            args.chunk_size,
            args.grad_accum,
            use_amp,
            True,
            args.seed + epoch,
            args.noise_fn_rate,
            args.noise_fp_rate,
            args.noise_sample_ratio,
            args.use_boundary_mask_fp,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            optimizer,
            scaler,
            device,
            args.num_points,
            args.chunk_size,
            args.grad_accum,
            use_amp,
            False,
            args.seed + epoch,
            0.0,
            0.0,
            0.0,
            False,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch} train={train_loss:.6f} val={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(args),
                    "epoch": epoch,
                    "val_loss": best_val,
                },
                best_path,
            )
            print(f"saved best: {best_path}")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
