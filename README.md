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

## Models

Versioned packages live under `v1/` to `v9/` (each with `model.py`, `preprocess.py`,
`model.pt`). Pure PyTorch checkpoints so leaderboard `torch.load` works.

| version | idea                                                                                          |
| ------- | --------------------------------------------------------------------------------------------- |
| v1      | hashed word/char n-gram bag + logreg (`EmbeddingBag` sum)                                     |
| v2      | v1 + structural path features (segments, ID, `/select`, slug length, year)                    |
| v3      | ensemble of v2 logreg + course-style EmbeddingBag MLP (averaged logits)                       |
| v4      | same as v3 but averages the n-grams instead of adding them up                                 |
| v5      | same as v4 but an actual ensemble, each branch gets its own loss and we average probabilities |
| v6      | not a real model, just predicts NBC to see how much of the leaderboard is NBC                 |
| v7      | same as v5 but only looks at the last part of the link like the baseline does                 |
| v8      | same as v7 but drops words with numbers, since the leaderboard only gives us headline words   |
| v9      | same as v8 but trained on 200k scraped links per site, 0.8291 on the leaderboard              |

```bash
uv run python scripts/build_splits.py
uv run python scripts/train_version.py --version v1
uv run python scripts/train_version.py --version v2
uv run python scripts/train_version.py --version v3
uv run python scripts/compare_versions.py
```

```bash
uv run python scripts/download_data.py --force
uv run python scripts/scrape_sitemaps.py --per-source 200000
uv run python scripts/combine_scraped_training_csv.py
V=v9
uv run python scripts/train_version.py --version $V --csv data/raw/url_combined.csv
uv run python starter/eval_project_b_2026-11-27.py --model $V/model.py --preprocess $V/preprocess.py --weights $V/model.pt --csv data/raw/url_holdout.csv
```
