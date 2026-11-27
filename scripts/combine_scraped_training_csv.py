import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import normalize_path, read_urls, split_url

TRAIN_CSV = ROOT / "data/raw/url_train_2026-11-27.csv"
SCRAPED_CSV = ROOT / "data/raw/scraped_urls.csv"
COMBINED_CSV = ROOT / "data/raw/url_combined.csv"
HOLDOUT_CSV = ROOT / "data/raw/url_holdout.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", type=float, default=0.2, help="Scraped share to hold out.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    starter = pd.DataFrame({"url": read_urls(str(TRAIN_CSV)), "source": "starter"})
    scraped = pd.DataFrame({"url": read_urls(str(SCRAPED_CSV)), "source": "scraped"})
    # holdout is only scraped links since thats closer to what the leaderboard looks like
    holdout = scraped.sample(frac=args.holdout, random_state=args.seed)
    combined = pd.concat([starter, scraped.drop(holdout.index)], ignore_index=True)
    paths = combined["url"].map(lambda url: normalize_path(split_url(url)[0]))
    combined = combined.loc[paths.drop_duplicates().index]

    combined.to_csv(COMBINED_CSV, index=False)
    holdout[["url"]].to_csv(HOLDOUT_CSV, index=False)
    print(combined["source"].value_counts().to_string())
    print(f"Wrote {len(combined):,} links to {COMBINED_CSV.relative_to(ROOT)}")
    print(f"Wrote {len(holdout):,} links to {HOLDOUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
