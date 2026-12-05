Its just v8 but trained on more data

# Train and eval

```
uv run python scripts/train_version.py --version v8 --csv data/raw/url_combined.csv --logreg-lr 1e-2 --lr 1e-3 --epochs 8
```
