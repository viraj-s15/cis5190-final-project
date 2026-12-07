"""Train v1 / v2 / v3 models and write versioned artifacts + package dirs."""

from __future__ import annotations

import argparse
import importlib.util
import random
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import assign_splits, build_dataset, read_urls  # noqa: E402

LABELS = ("FoxNews", "NBC")


def load_version_module(version: str) -> ModuleType:
    model_path = ROOT / version / "model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing {model_path}")
    spec = importlib.util.spec_from_file_location(f"{version}_model", model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_labels(labels: list[str], label_names: tuple[str, ...] = LABELS) -> torch.Tensor:
    index = {name: i for i, name in enumerate(label_names)}
    return torch.tensor([index[str(lab)] for lab in labels], dtype=torch.long)


@torch.no_grad()
def eval_split(
    model: nn.Module,
    texts: list[str],
    y: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for start in tqdm(range(0, len(texts), batch_size), desc="eval", unit="batch", leave=False):
        batch_texts = texts[start : start + batch_size]
        targets = y[start : start + batch_size].to(device)
        logits = model.logits_for_texts(batch_texts)
        loss = criterion(logits, targets)
        total_loss += float(loss.item()) * len(batch_texts)
        total_correct += int((logits.argmax(-1) == targets).sum().item())
        total += len(batch_texts)
    return total_loss / max(total, 1), total_correct / max(total, 1)


def train_epoch(
    model: nn.Module,
    texts: list[str],
    y: torch.Tensor,
    *,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    order = np.random.permutation(len(texts))
    total_loss = 0.0
    total_correct = 0
    total = 0
    for start in tqdm(range(0, len(texts), batch_size), desc="train", unit="batch", leave=False):
        idx = order[start : start + batch_size]
        batch_texts = [texts[i] for i in idx]
        targets = y[idx].to(device)
        optimizer.zero_grad(set_to_none=True)
        if hasattr(model, "loss_for_texts"):
            loss, logits = model.loss_for_texts(batch_texts, targets)
        else:
            logits = model.logits_for_texts(batch_texts)
            loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(batch_texts)
        total_correct += int((logits.argmax(-1) == targets).sum().item())
        total += len(batch_texts)
    return total_loss / max(total, 1), total_correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", choices=["v1", "v2", "v3", "v4", "v5", "v7", "v8", "v9", "v9m", "v10"], required=True
    )
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "url_train.csv")
    parser.add_argument("--text-view", choices=["full", "no_id", "slug"], default="full")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    # the logreg averages ~150 hashed ngram weights so it learns way slower than the mlp at the same lr
    parser.add_argument("--logreg-lr", type=float, default=1e-2, help="v5 only, lr for the logreg.")
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # MLP branch benefits from a slightly lower LR.
    if args.version in ("v3", "v4") and args.lr == 0.05:
        args.lr = 0.01
    if args.version in ("v5", "v7", "v8", "v9", "v10") and args.lr == 0.05:
        args.lr = 1e-3

    run_start = time.perf_counter()
    set_seed(args.seed)
    device = torch.device(args.device)
    version_dir = ROOT / args.version
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mod = load_version_module(args.version)
    NewsClassifier = mod.NewsClassifier
    save_checkpoint = mod.save_checkpoint

    urls = read_urls(str(args.csv))
    data = build_dataset(urls)
    data = data[data["label"].isin(LABELS)].copy()
    data["split"] = assign_splits(data, seed=args.seed)

    text_col = {
        "full": "text_full",
        "no_id": "text_no_id",
        "slug": "text_slug",
    }[args.text_view]

    splits = {name: data[data["split"] == name] for name in ("train", "val", "test")}
    texts = {name: frame[text_col].tolist() for name, frame in splits.items()}
    labels = {name: encode_labels(frame["label"].tolist()) for name, frame in splits.items()}

    model = NewsClassifier(weights_path="__no_weights__.pth").to(device)
    if hasattr(model, "param_groups"):
        params = model.param_groups(args.logreg_lr, args.lr)
    else:
        params = model.parameters()
    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        tr_loss, tr_acc = train_epoch(
            model,
            texts["train"],
            labels["train"],
            optimizer=optimizer,
            batch_size=args.batch_size,
            device=device,
        )
        va_loss, va_acc = eval_split(
            model,
            texts["val"],
            labels["val"],
            batch_size=args.batch_size,
            device=device,
        )
        print(
            f"[{args.version}] epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
            f"{time.perf_counter() - epoch_start:.1f}s"
        )
        if va_acc >= best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # v9 fits the logreg/MLP mix on val after both branches have trained
    if hasattr(model, "tune_mix"):
        stats = model.tune_mix(texts["val"], labels["val"], batch_size=args.batch_size)
        print(
            f"[{args.version}] mix alpha={stats['alpha']:.1f} | "
            f"val logreg {stats['logreg_acc']:.4f} | "
            f"mlp {stats['mlp_acc']:.4f} | "
            f"mix {stats['mix_acc']:.4f}"
        )

    model.cpu()
    for name in ("train", "val", "test"):
        loss, acc = eval_split(
            model,
            texts[name],
            labels[name],
            batch_size=args.batch_size,
            device=torch.device("cpu"),
        )
        print(f"[{args.version}] {name:5s} n={len(texts[name]):4d} loss={loss:.4f} acc={acc:.4f}")

    wrapped = artifacts_dir / f"{args.version}_wrapped.pt"
    plain = artifacts_dir / f"{args.version}.pt"
    save_checkpoint(wrapped, model, label_names=LABELS)
    torch.save(model.state_dict(), plain)
    print(f"[{args.version}] Saved {plain}")

    # Keep version folder submission-ready (model.py already lives here).
    shutil.copy2(ROOT / "src" / "preprocess.py", version_dir / "preprocess.py")
    torch.save(model.state_dict(), version_dir / "model.pt")
    print(f"[{args.version}] Packaged {version_dir / 'model.pt'}")
    print(f"[{args.version}] Total time {time.perf_counter() - run_start:.1f}s")


if __name__ == "__main__":
    main()
