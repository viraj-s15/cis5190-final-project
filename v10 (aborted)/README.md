# V10

V10 starts from the V9 headline-only two-branch classifier: a weighted hashed
word/character n-gram linear branch and a hashed word-bag MLP. The default
probability mix starts at 50/50. During training, V10 searches logreg weights
from 30% to 70% in 10-point increments and selects the value with best validation
accuracy; the selected value is saved in its checkpoint.

Train on the combined starter and scraped data, then evaluate on the scraped
holdout:

```powershell
uv run python scripts/train_version.py --version v10 --csv data/raw/url_combined.csv --logreg-lr 1e-2 --lr 1e-3 --epochs 8
uv run python starter/eval_project_b_2026-11-27.py --model v10/model.py --preprocess v10/preprocess.py --weights v10/model.pt --csv data/raw/url_holdout.csv
```

The initial V10 checkpoint is copied from V9. Since it predates the saved mix
weight, V10 uses the 50/50 default until V10 is trained and its validation mix
is saved.
