"""Train hashed n-gram embedding (non-IDF) + logreg"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import LABELS, NewsClassifier, save_checkpoint, texts_to_bag
from preprocess import assign_splits, build_dataset, read_urls  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_labels(labels: list[str], label_names: tuple[str, ...] = LABELS) -> torch.Tensor:
    index = {name: i for i, name in enumerate(label_names)}
    return torch.tensor([index[str(lab)] for lab in labels], dtype=torch.long)


@torch.no_grad()
def eval_split(
    model: NewsClassifier,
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
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        targets = y[start : start + batch_size].to(device)
        token_ids, offsets = texts_to_bag(
            batch_texts, model.num_buckets, use_char=model.use_char
        )
        logits = model(token_ids.to(device), offsets.to(device))
        loss = criterion(logits, targets)
        total_loss += float(loss.item()) * len(batch_texts)
        total_correct += int((logits.argmax(-1) == targets).sum().item())
        total += len(batch_texts)
    return total_loss / max(total, 1), total_correct / max(total, 1)


def train_epoch(
    model: NewsClassifier,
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
    for start in range(0, len(texts), batch_size):
        idx = order[start : start + batch_size]
        batch_texts = [texts[i] for i in idx]
        targets = y[idx].to(device)
        token_ids, offsets = texts_to_bag(
            batch_texts, model.num_buckets, use_char=model.use_char
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(token_ids.to(device), offsets.to(device))
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(batch_texts)
        total_correct += int((logits.argmax(-1) == targets).sum().item())
        total += len(batch_texts)
    return total_loss / max(total, 1), total_correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "url_train.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "logreg.pt")
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission")
    parser.add_argument("--text-view", choices=["full", "no_id", "slug"], default="full")
    parser.add_argument("--no-char", action="store_true", help="Word n-grams only.")
    parser.add_argument("--num-buckets", type=int, default=200_000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    urls = read_urls(str(args.csv))
    data = build_dataset(urls)
    data = data[data["label"].isin(LABELS)].copy()
    data["split"] = assign_splits(data, seed=args.seed)

    text_col = {
        "full": "text_full",
        "no_id": "text_no_id",
        "slug": "text_slug",
    }[args.text_view]

    splits = {
        name: data[data["split"] == name]
        for name in ("train", "val", "test")
    }
    texts = {name: frame[text_col].tolist() for name, frame in splits.items()}
    labels = {
        name: encode_labels(frame["label"].tolist()) for name, frame in splits.items()
    }

    model = NewsClassifier(
        num_buckets=args.num_buckets,
        use_char=not args.no_char,
        weights_path="__no_weights__.pth",
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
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
            f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
            f"| val loss {va_loss:.4f} acc {va_acc:.4f}"
        )
        if va_acc >= best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.cpu()
    for name in ("train", "val", "test"):
        loss, acc = eval_split(
            model,
            texts[name],
            labels[name],
            batch_size=args.batch_size,
            device=torch.device("cpu"),
        )
        print(f"{name:5s} n={len(texts[name]):4d} loss={loss:.4f} acc={acc:.4f}")

    save_checkpoint(args.output, model, label_names=LABELS)


    sub = args.submission_dir
    sub.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src" / "model.py", sub / "model.py")
    shutil.copy2(ROOT / "src" / "preprocess.py", sub / "preprocess.py")
    # Save a plain state_dict as well so eval_project_b's torch.load + load_state_dict works.
    torch.save(model.state_dict(), sub / "model.pt")
    print(f"Wrote submission package to {sub}")


if __name__ == "__main__":
    main()
