# v4

- Same as v3 but insteading of summing up the ngrams it averages
- theres no other change, i copy pasted majority of the code and removed the typing library cos this is python 3.14

# Training and evaluation

```
uv run python scripts/train_version.py --version v4 --csv data/raw/url_combined.csv --epochs 3
uv run python starter/eval_project_b.py --model v4/model.py --preprocess v4/preprocess.py --weights v4/model.pt --csv data/raw/url_holdout.csv
```
