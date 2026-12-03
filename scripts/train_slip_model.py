#!/usr/bin/env python3
"""Train a lightweight temporal neural network (1D CNN or LSTM) for wheel-slip estimation.

Inputs:
  - `X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy`
  - `scaler_stats.json` (produced by `scripts/build_windows.py`)

Outputs:
  - Best model checkpoint `slip_model.pt` (includes architecture config & scaler stats)
  - `training_metrics.json` (val/test MAE, RMSE, and single-window CPU latency in ms)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SlipCNN1D(nn.Module):
    """Lightweight 1D temporal CNN mapping (B, W, F) -> (B, out_dim) slip estimates (e_v, gt_vy)."""

    def __init__(
        self,
        in_features: int = 7,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        mid_dim = max(16, hidden_dim // 2)
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, mid_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mid_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: (B, W, F) -> Conv1d expects (B, F, W)
        h = self.conv(x.transpose(1, 2))
        out = self.head(h)
        return out.squeeze(-1) if self.out_dim == 1 else out


class SlipLSTM(nn.Module):
    """Lightweight 2-layer LSTM mapping (B, W, F) -> (B, out_dim) slip estimates (e_v, gt_vy)."""

    def __init__(
        self,
        in_features: int = 7,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.ReLU(inplace=True),
            nn.Linear(max(16, hidden_dim // 2), out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        pred = self.head(last_hidden)
        return pred.squeeze(-1) if self.out_dim == 1 else pred


def build_model(
    arch: str,
    in_features: int = 7,
    hidden_dim: int = 64,
    dropout: float = 0.15,
    out_dim: int = 2,
) -> nn.Module:
    """Factory for supported slip-estimator architectures."""
    arch_l = arch.lower()
    if arch_l == "cnn1d":
        return SlipCNN1D(in_features=in_features, hidden_dim=hidden_dim, dropout=dropout, out_dim=out_dim)
    if arch_l == "lstm":
        return SlipLSTM(in_features=in_features, hidden_dim=hidden_dim, dropout=dropout, out_dim=out_dim)
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'cnn1d' or 'lstm'.")


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Compute MAE and RMSE on a numpy dataset split."""
    if len(y) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "count": 0}

    model.eval()
    preds: list[np.ndarray] = []
    for start in range(0, len(y), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size]).to(device)
        preds.append(model(xb).cpu().numpy())

    y_pred = np.concatenate(preds, axis=0)
    err = y_pred - y
    metrics: dict[str, float] = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "count": int(len(y)),
    }
    if y.ndim == 2 and y.shape[1] >= 2:
        metrics["e_v_mae"] = float(np.mean(np.abs(err[:, 0])))
        metrics["e_v_rmse"] = float(np.sqrt(np.mean(err[:, 0] ** 2)))
        metrics["vy_mae"] = float(np.mean(np.abs(err[:, 1])))
        metrics["vy_rmse"] = float(np.sqrt(np.mean(err[:, 1] ** 2)))
    return metrics


@torch.no_grad()
def benchmark_cpu_latency_ms(
    model: nn.Module,
    window_size: int,
    in_features: int,
    n_warmup: int = 50,
    n_runs: int = 500,
) -> dict[str, float]:
    """Measure single-window CPU inference latency in milliseconds."""
    cpu_model = model.to(torch.device("cpu")).eval()
    sample = torch.zeros((1, window_size, in_features), dtype=torch.float32)

    for _ in range(n_warmup):
        _ = cpu_model(sample)

    times_ms = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        t0 = time.perf_counter()
        _ = cpu_model(sample)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
    }


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 1D CNN or LSTM wheel-slip estimator on windowed orchard data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("~/orchard_data/windows").expanduser(),
        help="Directory containing X_*.npy, y_*.npy, and scaler_stats.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/orchard_data/models").expanduser(),
        help="Directory to save slip_model.pt and training_metrics.json.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["cnn1d", "lstm"],
        default="cnn1d",
        help="Model architecture: 'cnn1d' or 'lstm' (default: cnn1d).",
    )
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden channel/state size.")
    parser.add_argument("--dropout", type=float, default=0.15, help="Dropout probability.")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs).")
    parser.add_argument(
        "--loss",
        type=str,
        choices=["huber", "mse"],
        default="huber",
        help="Regression loss function (default: huber / SmoothL1).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = args.data_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(data_dir / "X_train.npy").astype(np.float32)
    y_train = np.load(data_dir / "y_train.npy").astype(np.float32)
    X_val = np.load(data_dir / "X_val.npy").astype(np.float32)
    y_val = np.load(data_dir / "y_val.npy").astype(np.float32)
    X_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(data_dir / "y_test.npy").astype(np.float32)

    scaler_path = data_dir / "scaler_stats.json"
    scaler_stats: dict[str, Any] = {}
    if scaler_path.exists():
        with open(scaler_path, "r", encoding="utf-8") as f:
            scaler_stats = json.load(f)

    window_size = int(X_train.shape[1])
    in_features = int(X_train.shape[2])
    out_dim = 1 if y_train.ndim == 1 else int(y_train.shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(
        arch=args.arch,
        in_features=in_features,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        out_dim=out_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Train] arch={args.arch} | out_dim={out_dim} | params={n_params:,} | device={device} | "
        f"train={len(y_train)}, val={len(y_val)}, test={len(y_test)}"
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    criterion = nn.SmoothL1Loss(beta=0.05) if args.loss == "huber" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.patience // 3)
    )

    best_val_rmse = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)

        train_loss = total_loss / max(1, len(y_train))
        val_metrics = evaluate_split(model, X_val, y_val, device)
        val_rmse = val_metrics["rmse"]
        scheduler.step(val_rmse)

        print(
            f"  Epoch {epoch:03d}/{args.epochs:03d} | train_loss={train_loss:.5f} | "
            f"val_MAE={val_metrics['mae']:.4f} m/s | val_RMSE={val_rmse:.4f} m/s"
        )

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[EarlyStop] No val RMSE improvement for {args.patience} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_final = evaluate_split(model, X_val, y_val, device)
    test_final = evaluate_split(model, X_test, y_test, device)
    latency = benchmark_cpu_latency_ms(model, window_size=window_size, in_features=in_features)

    ckpt_path = out_dir / "slip_model.pt"
    checkpoint = {
        "arch": args.arch,
        "in_features": in_features,
        "out_dim": out_dim,
        "window_size": window_size,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "feature_cols": scaler_stats.get("feature_cols", []),
        "target_cols": scaler_stats.get("target_cols", ["e_v"] if out_dim == 1 else ["e_v", "gt_vy"]),
        "scaler_mean": scaler_stats.get("mean", [0.0] * in_features),
        "scaler_std": scaler_stats.get("std", [1.0] * in_features),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "cpu_latency_ms": latency,
    }
    torch.save(checkpoint, ckpt_path)

    metrics_path = out_dir / "training_metrics.json"
    metrics_payload = {
        "arch": args.arch,
        "num_params": n_params,
        "val": val_final,
        "test": test_final,
        "cpu_latency_ms": latency,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n=== Training Summary ===")
    print(f"  Val  MAE={val_final['mae']:.4f} m/s | RMSE={val_final['rmse']:.4f} m/s")
    if "e_v_rmse" in val_final:
        print(f"       e_v RMSE={val_final['e_v_rmse']:.4f} m/s | vy RMSE={val_final['vy_rmse']:.4f} m/s")
    print(f"  Test MAE={test_final['mae']:.4f} m/s | RMSE={test_final['rmse']:.4f} m/s")
    if "e_v_rmse" in test_final:
        print(f"       e_v RMSE={test_final['e_v_rmse']:.4f} m/s | vy RMSE={test_final['vy_rmse']:.4f} m/s")
    print(f"  CPU Latency (1 window): mean={latency['mean_ms']:.3f} ms | p95={latency['p95_ms']:.3f} ms")
    print(f"  Saved weights -> {ckpt_path}")


if __name__ == "__main__":
    main()
