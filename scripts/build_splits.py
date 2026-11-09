"""Build processed URL splits from data/raw/url_train.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import assign_splits, build_dataset, read_urls  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "url_train.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    urls = read_urls(str(args.csv))
    data = build_dataset(urls)
    data["split"] = assign_splits(data, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out_dir / "urls_processed.csv", index=False)
    for split in ["train", "val", "test"]:
        data.loc[data["split"] == split, ["url"]].to_csv(
            args.out_dir / f"url_{split}.csv", index=False
        )

    counts = data["split"].value_counts().to_dict()
    print(f"Wrote splits to {args.out_dir}")
    print(f"rows={len(data)} splits={counts}")


if __name__ == "__main__":
    main()
