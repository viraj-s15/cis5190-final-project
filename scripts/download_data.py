"""Download the official Project B dataset and unmodified course starter code.

Run from final_project with: uv run python scripts/download_data.py
Source: the News project folder linked in the project brief, Sections 2 and 4.
"""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import gdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FOLDER = "https://drive.google.com/drive/folders/1CrpTTqGcI4T7lcrDCsgp_vbw4LAKmNJB"
FILES = {
    "data/raw/url_train.csv": "1scp_6TpRLCGCog6zyqMQbRqGvUpJ7JMV",
    "starter/eval_project_b.py": "1c4w4uCBc_UQUlgyHJ-VGR4qjRimN8rOi",
    "starter/model_template.py": "1wkQpDmYjiaK2UZZc2eg0K90JmHxj3ioJ",
    "starter/preprocess_template.py": "1vpNggs0qskMDQHJZJ4mUOBNS1G54fXa4",
    "starter/tested_baseline/model.py": "10OHdWubHtHxia-FKCx94Doa5wz_ZNyva",
    "starter/tested_baseline/preprocess.py": "1MJTbtZT8WVhOYkp4sfz377fPTew-SvwX",
    "starter/tested_baseline/train_baseline.py": "1ws0mRlqlu3nSPcWVqRDxMpKswyW2p8YF",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Replace existing downloaded files.")
    args = parser.parse_args()

    print(f"Source: {SOURCE_FOLDER}")
    for relative_path, file_id in FILES.items():
        destination = ROOT / relative_path
        if destination.exists() and not args.force:
            print(f"Already exists: {relative_path}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            result = gdown.download(id=file_id, output=str(temporary), quiet=False)
            if result is None:
                raise RuntimeError(f"Download failed: {relative_path}")
            if relative_path.endswith(".csv"):
                with temporary.open(newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    if reader.fieldnames != ["url"] or not list(reader):
                        raise ValueError("Expected a nonempty CSV with a single url column.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    dataset = ROOT / "data/raw/url_train.csv"
    with dataset.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(urlsplit(row["url"]).hostname for row in rows)
    print(f"\nDataset: {dataset.relative_to(ROOT)}")
    print(f"Rows: {len(rows):,}; unique URLs: {len({row['url'] for row in rows}):,}")
    for host, count in sorted(counts.items(), key=lambda item: str(item[0])):
        print(f"  {host}: {count:,}")
    print(f"SHA-256: {hashlib.sha256(dataset.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
