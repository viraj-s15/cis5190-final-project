---
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.csv
      - split: validation
        path: validation.csv
      - split: test
        path: test.csv
      - split: holdout
        path: holdout.csv
---

# CIS 5190 Final Project Dataset

- Each row is a news link and the site it came from, which is Fox News or NBC.
- 4,800 links came from the course starter data, and we took the rest from the Fox News and NBC News sitemaps.
- 20% of the sitemap links are in the holdout split, and we did not used them for training.
- We split the other links 70/15/15 into train, validation and test split.
- Train has 227,355 links, with 113,537 FoxNews and 113,818 NBC links.
- Validation has 48,723 links, with 24,330 FoxNews and 24,393 NBC links.
- Test has 48,722 links, with 24,330 FoxNews and 24,392 NBC links.
- Holdout has 80,000 links, with 40,175 FoxNews and 39,825 NBC links.
