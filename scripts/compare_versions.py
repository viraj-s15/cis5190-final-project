"""Compare v1 / v2 / v3 on val/test with leaderboard-style eval + hub breakdown."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "src"))

from preprocess import normalize_path, path_features, split_url  # noqa: E402


def _dynamic_import(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _instantiate(model_mod):
    for cls_name in ("Model", "NewsClassifier"):
        if hasattr(model_mod, cls_name):
            cls = getattr(model_mod, cls_name)
            try:
                return cls(weights_path="__no_weights__.pth")
            except TypeError:
                return cls()
    return model_mod.get_model()


def _load_weights(model, ckpt_path: Path):
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        sd = checkpoint["state_dict"]
    else:
        sd = checkpoint
    filtered = {
        k: v
        for k, v in sd.items()
        if k in model.state_dict() and isinstance(v, torch.Tensor)
        and model.state_dict()[k].shape == v.shape
    }
    model.load_state_dict(filtered, strict=False)
    model.eval()
    return model


def _hide_answers(csv_path: Path) -> tuple[list[str], list[str], str]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "url":
        rows = rows[1:]
    labels: list[str] = []
    links: list[str] = []
    full_urls: list[str] = []
    for row in rows:
        if not row or not row[0].strip():
            continue
        url = row[0].strip()
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if "foxnews" in host:
            labels.append("FoxNews")
        elif "nbcnews" in host:
            labels.append("NBC")
        else:
            continue
        links.append((parsed.path or "/") + ("?" + parsed.query if parsed.query else ""))
        full_urls.append(url)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8")
    writer = csv.writer(tmp)
    writer.writerow(["url"])
    writer.writerows([[link] for link in links])
    tmp.close()
    return labels, full_urls, tmp.name


def _page_bucket(url: str) -> str:
    path, label = split_url(url)
    path = normalize_path(path)
    feats = path_features(path)
    if feats["top_section"] == "select":
        return "shopping"
    if label == "NBC" and not feats["has_id"]:
        return "hub"
    return "article"


def evaluate_version(
    version: str,
    csv_path: Path,
    batch_size: int = 32,
) -> dict:
    version_dir = ROOT / version
    model_mod = _dynamic_import(version_dir / "model.py", f"cmp_{version}_model")
    preproc_mod = _dynamic_import(version_dir / "preprocess.py", f"cmp_{version}_pre")
    model = _instantiate(model_mod)
    weights = version_dir / "model.pt"
    if not weights.is_file():
        weights = ROOT / "artifacts" / f"{version}.pt"
    model = _load_weights(model, weights)

    targets, full_urls, hidden_csv = _hide_answers(csv_path)
    X, _ = preproc_mod.prepare_data(hidden_csv)
    inputs = list(X)
    if len(inputs) != len(targets):
        raise RuntimeError(
            f"{version}: prepare_data returned {len(inputs)} for {len(targets)} rows"
        )

    preds: list[str] = []
    total_s = 0.0
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i : i + batch_size]
        start = time.perf_counter()
        batch_preds = model.predict(batch)
        total_s += time.perf_counter() - start
        preds.extend(list(batch_preds))

    correct = [int(p == t) for p, t in zip(preds, targets)]
    acc = sum(correct) / max(len(targets), 1)
    avg_ms = (total_s / max(len(targets), 1)) * 1000.0

    buckets = {"hub": [], "shopping": [], "article": []}
    for url, ok in zip(full_urls, correct):
        buckets[_page_bucket(url)].append(ok)

    def _bucket_acc(name: str) -> float | None:
        vals = buckets[name]
        if not vals:
            return None
        return sum(vals) / len(vals)

    return {
        "version": version,
        "n": len(targets),
        "accuracy": acc,
        "avg_infer_ms": avg_ms,
        "hub_n": len(buckets["hub"]),
        "hub_acc": _bucket_acc("hub"),
        "shopping_n": len(buckets["shopping"]),
        "shopping_acc": _bucket_acc("shopping"),
        "article_n": len(buckets["article"]),
        "article_acc": _bucket_acc("article"),
    }


def _fmt(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{x:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["v1", "v2", "v3", "v4", "v5", "v7", "v8", "v9", "v10"],
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["val", "test", "train"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "comparison.md",
    )
    args = parser.parse_args()

    # Ensure processed CSVs exist.
    processed = ROOT / "data" / "processed"
    for split in args.splits:
        csv_path = processed / f"url_{split}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"Missing {csv_path}; run scripts/build_splits.py first")

    rows: list[dict] = []
    for split in args.splits:
        csv_path = processed / f"url_{split}.csv"
        for version in args.versions:
            print(f"Evaluating {version} on {split}...")
            metrics = evaluate_version(version, csv_path, batch_size=args.batch_size)
            metrics["split"] = split
            rows.append(metrics)
            print(
                f"  acc={metrics['accuracy']:.4f} "
                f"hub={_fmt(metrics['hub_acc'])} "
                f"ms={metrics['avg_infer_ms']:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Version comparison",
        "",
        "| version | split | n | accuracy | hub_acc (n) | shopping_acc (n) | article_acc (n) | avg_infer_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['version']} | {r['split']} | {r['n']} | {r['accuracy']:.4f} | "
            f"{_fmt(r['hub_acc'])} ({r['hub_n']}) | "
            f"{_fmt(r['shopping_acc'])} ({r['shopping_n']}) | "
            f"{_fmt(r['article_acc'])} ({r['article_n']}) | "
            f"{r['avg_infer_ms']:.3f} |"
        )
    lines.append("")
    args.out.write_text("\n".join(lines), encoding="utf-8")

    csv_out = args.out.with_suffix(".csv")
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {args.out}")
    print(f"Wrote {csv_out}")


if __name__ == "__main__":
    main()
