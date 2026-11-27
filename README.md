# News source classification

CIS 5190 Project B: classify Fox News vs NBC from article link text only.

## Environment

Use Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python scripts/download_data.py
```

If Drive download fails, place `url_train.csv` at `data/raw/url_train.csv`.

## Dataset and starter code

https://drive.google.com/drive/folders/1CrpTTqGcI4T7lcrDCsgp_vbw4LAKmNJB

- `data/raw/url_train.csv`: original training CSV (`url` column).
- `starter/eval_project_b.py`: local evaluator that mirrors the leaderboard.
- `starter/model_template.py` and `starter/preprocess_template.py`: submission templates.
- `starter/tested_baseline/`: course neural baseline.

## Models (v1 → v2 → v3)

Versioned packages live under `v1/`, `v2/`, `v3/` (each with `model.py`, `preprocess.py`,
`model.pt`). Pure PyTorch checkpoints so leaderboard `torch.load` works.

| version | idea                                                                       |
| ------- | -------------------------------------------------------------------------- |
| v1      | hashed word/char n-gram bag + logreg (`EmbeddingBag` sum)                  |
| v2      | v1 + structural path features (segments, ID, `/select`, slug length, year) |
| v3      | ensemble of v2 logreg + course-style EmbeddingBag MLP (averaged logits)    |

```bash
uv run python scripts/build_splits.py
uv run python scripts/train_version.py --version v1
uv run python scripts/train_version.py --version v2
uv run python scripts/train_version.py --version v3
uv run python scripts/compare_versions.py
```

`submission/` currently mirrors **v2** (best overall val + test). Comparison table:
`artifacts/comparison.md`.

Upload `submission/model.py`, `preprocess.py`, and `model.pt` with your 6-digit Group ID.

## Run the scraper and train on the combined data

`uv run python scripts/scrape_sitemaps.py`

### Combine scraped and existing training csv

`uv run python scripts/combine_scraped_training_csv.py`

### Train

#### Make the train/test splits

`uv run python scripts/build_splits.py --csv data/raw/url_combined.csv`

#### Train it

`uv run python scripts/train_version.py --version v3 --csv data/raw/url_combined.csv`

##### Test it on our own test set

`uv run python starter/eval_project_b.py --model v3/model.py --preprocess v3/preprocess.py --weights v3/model.pt --csv data/raw/url_holdout.csv`
