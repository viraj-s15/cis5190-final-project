# News source classification

## Environment

Use Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python scripts/download_data.py
```

## Dataset and starter code

https://drive.google.com/drive/folders/1CrpTTqGcI4T7lcrDCsgp_vbw4LAKmNJB

Script sets this up

- `data/raw/url_train.csv`: the original training CSV, with a single `url` column.
- `starter/eval_project_b.py`: professors local evaluation script.
- `starter/model_template.py` and `starter/preprocess_template.py`: submission templates.
- `starter/tested_baseline/`: the supplied baseline model, preprocessing, and training script.