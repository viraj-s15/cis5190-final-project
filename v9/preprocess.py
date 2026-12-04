import re
from urllib.parse import unquote, urlsplit

import pandas as pd

FOX = "FoxNews"
NBC = "NBC"

ID_PATTERN = re.compile(r"-(ncna|rcna)(\d+)$")
YEAR_PATTERN = re.compile(r"20[12]\d")


def read_urls(csv_path: str) -> list[str]:
    """Read the `url` column. Keeps every row in order."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "url" not in df.columns:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=None)
        return df.iloc[:, 0].str.strip().tolist()
    return df["url"].str.strip().tolist()


def label_from_host(host: str) -> str:
    """FoxNews, NBC, or empty if unknown."""
    host = (host or "").lower()
    if "foxnews" in host:
        return FOX
    if "nbcnews" in host:
        return NBC
    return ""


def split_url(url: str) -> tuple[str, str]:
    """Return (path, label). Grader input has no hostname, so the label is empty."""
    url = (url or "").strip()
    if url.startswith("/") or ("://" not in url and "." not in url.split("/", 1)[0]):
        return url, ""  # grader input, with or without the leading slash
    if url and "://" not in url:
        url = "https://" + url  # e.g. "www.foxnews.com/politics/..."
    parts = urlsplit(url)
    return parts.path, label_from_host(parts.netloc)


def normalize_path(path: str) -> str:
    """Lowercase, decode, and remove the query, fragment, and extra slashes."""
    path = (path or "").split("#", 1)[0].split("?", 1)[0]
    path = unquote(path).strip().lower()
    path = re.sub(r"/+", "/", path).rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    return path


def path_features(path: str) -> dict:
    """Features from a normalized path. These are the URL-structure features from exploration notebook."""
    segments = [s for s in path.split("/") if s]
    slug = segments[-1] if segments else ""
    id_match = ID_PATTERN.search(slug)
    clean_slug = ID_PATTERN.sub("", slug)
    words = [w for w in clean_slug.split("-") if w]
    year = YEAR_PATTERN.search(clean_slug)
    return {
        "n_segments": len(segments),
        "top_section": segments[0] if len(segments) > 1 else "",
        "section": "/".join(segments[:-1]),
        "slug": slug,
        "id_prefix": id_match.group(1) if id_match else "",
        "id_num": int(id_match.group(2)) if id_match else None,
        "has_id": id_match is not None,
        "clean_slug": clean_slug,
        "n_words": len(words),
        "year": year.group(0) if year else "",
    }


def text_views(path: str, features: dict) -> dict:
    """The three inputs compared in exploration section 6."""
    return {
        "text_full": path,
        "text_no_id": ID_PATTERN.sub("", path),
        "text_slug": features["clean_slug"].replace("-", " "),
    }


def dup_key(clean_slug: str) -> str:
    """Near-duplicate key. Drops years, keeps the first 4 words."""
    no_years = re.sub(r"-?20[12]\d", "", clean_slug)
    return "-".join([w for w in no_years.split("-") if w][:4])


def page_type(label: str, features: dict) -> str:
    """Page type from exploration section 5."""
    if features["top_section"] == "select":
        return "shopping"
    if label == NBC and not features["has_id"]:
        return "hub"
    return "article"


def prepare_data(csv_path: str) -> tuple[list[str], list[str]]:
    """Grader entry point. One normalized path per row, in order."""
    X: list[str] = []
    y: list[str] = []
    for url in read_urls(csv_path):
        path, label = split_url(url)
        X.append(normalize_path(path))
        y.append(label)
    return X, y


def build_dataset(urls: list[str]) -> pd.DataFrame:
    """One row per URL with all features."""
    rows = []
    for url in urls:
        raw_path, label = split_url(url)
        path = normalize_path(raw_path)
        feats = path_features(path)
        rows.append(
            {
                "url": url,
                "label": label,
                "path": path,
                **feats,
                **text_views(path, feats),
                "dup_key": dup_key(feats["clean_slug"]),
                "page_type": page_type(label, feats),
            }
        )
    return pd.DataFrame(rows)


def assign_splits(data: pd.DataFrame, n_folds: int = 20, seed: int = 0) -> pd.Series:
    """70/15/15, grouped by `dup_key`. Folds 0-2 are test, 3-5 val, the rest train."""
    from sklearn.model_selection import StratifiedGroupKFold

    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split = pd.Series("train", index=data.index)
    for fold, (_, idx) in enumerate(folds.split(data, data["label"], groups=data["dup_key"])):
        if fold < 3:
            split.iloc[idx] = "test"
        elif fold < 6:
            split.iloc[idx] = "val"
    return split


if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/url_train.csv"
    X, y = prepare_data(csv_path)
    print(f"{len(X)} rows")
    for x, label in list(zip(X, y))[:5]:
        print(label or "-", x)
