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

## Initial model (hashed n-gram embedding + logistic regression)

`src/model.py` turns each URL path into hashed word (1–2) and character (2–5) n-grams
(`EmbeddingBag` bag), then classifies with a linear layer (logistic regression). Pure
PyTorch so `model.pt` loads under the leaderboard `torch.load` contract.
`src/preprocess.py` returns one normalized path per row.

```bash
uv run python scripts/build_splits.py
uv run python scripts/train_logreg.py
uv run python starter/eval_project_b.py \
  --model submission/model.py \
  --preprocess submission/preprocess.py \
  --csv data/processed/url_val.csv \
  --weights submission/model.pt
```

Training writes:

- `artifacts/logreg.pt`
- `submission/model.py`, `submission/preprocess.py`, `submission/model.pt`

Upload the three files under `submission/` to the Hugging Face leaderboard, with your
6-digit Group ID.
