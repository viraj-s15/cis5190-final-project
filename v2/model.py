"""v2: hashed n-gram logreg + structural URL features for Project B.

Same bag-of-ngrams EmbeddingBag as v1, plus a linear head over path-structure
features (segment count, NBC-style ID, /select, slug length, year flag).
All features are derived from the path string alone at inference time.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn

LABELS = ("FoxNews", "NBC")

_WORD_RE = re.compile(r"[a-z0-9]+")
_ID_RE = re.compile(r"-(ncna|rcna)(\d+)$")
_YEAR_RE = re.compile(r"20[12]\d")

STRUCT_DIM = 5


def _stable_hash(token: str, num_buckets: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % num_buckets


def extract_ngrams(text: str, *, use_char: bool = True) -> list[str]:
    text = (text or "").lower()
    words = _WORD_RE.findall(text)
    grams: list[str] = list(words)
    grams.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
    if use_char:
        chunks = re.split(r"[^a-z0-9]+", text)
        for chunk in chunks:
            if not chunk:
                continue
            padded = f" {chunk} "
            for n in range(2, 6):
                if len(padded) < n:
                    continue
                grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


def structural_features(path: str) -> list[float]:
    """Dense structure vector derived only from a normalized path."""
    path = (path or "").lower().strip()
    segments = [s for s in path.split("/") if s]
    slug = segments[-1] if segments else ""
    clean_slug = _ID_RE.sub("", slug)
    words = [w for w in clean_slug.split("-") if w]
    n_segments = float(len(segments))
    has_id = 1.0 if _ID_RE.search(slug) else 0.0
    is_select = 1.0 if (segments and segments[0] == "select") else 0.0
    n_words = float(len(words))
    has_year = 1.0 if _YEAR_RE.search(clean_slug) else 0.0
    # Mild scaling so magnitudes sit near binary flags.
    return [
        n_segments / 5.0,
        has_id,
        is_select,
        math.log1p(n_words) / 3.0,
        has_year,
    ]


def texts_to_bag(
    texts: Sequence[str],
    num_buckets: int,
    *,
    use_char: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_ids: list[int] = []
    offsets: list[int] = []
    cursor = 0
    for text in texts:
        offsets.append(cursor)
        grams = extract_ngrams(text, use_char=use_char)
        ids = [_stable_hash(g, num_buckets) for g in grams] or [0]
        all_ids.extend(ids)
        cursor += len(ids)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


def texts_to_struct(texts: Sequence[str]) -> torch.Tensor:
    return torch.tensor([structural_features(t) for t in texts], dtype=torch.float32)


class NewsClassifier(nn.Module):
    """Leaderboard entry: ``predict(batch)`` -> list of FoxNews/NBC labels."""

    def __init__(
        self,
        num_buckets: int = 200_000,
        num_classes: int = 2,
        use_char: bool = True,
        weights_path: str | None = None,
    ) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.num_classes = int(num_classes)
        self.use_char = bool(use_char)
        self.embedding = nn.EmbeddingBag(self.num_buckets, self.num_classes, mode="sum")
        self.struct_linear = nn.Linear(STRUCT_DIM, self.num_classes)
        self.bias = nn.Parameter(torch.zeros(self.num_classes))
        self.label_names: list[str] = list(LABELS)
        if weights_path and weights_path != "__no_weights__.pth":
            self._try_load(weights_path)

    def _try_load(self, path: str) -> None:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                return
        names = None
        state = blob
        if isinstance(blob, dict):
            names = blob.get("label_names")
            state = blob.get("state_dict", blob)
        if isinstance(state, dict):
            filtered = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
            if filtered:
                self.load_state_dict(filtered, strict=False)
        if names:
            self.label_names = [str(x) for x in names]

    def forward(
        self,
        token_ids: torch.Tensor,
        offsets: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        ngram_logits = self.embedding(token_ids, offsets)
        struct_logits = self.struct_linear(struct_feats)
        return ngram_logits + struct_logits + self.bias

    def logits_for_texts(self, texts: Sequence[str]) -> torch.Tensor:
        token_ids, offsets = texts_to_bag(
            texts, self.num_buckets, use_char=self.use_char
        )
        struct = texts_to_struct(texts)
        device = self.bias.device
        return self.forward(
            token_ids.to(device),
            offsets.to(device),
            struct.to(device),
        )

    @torch.no_grad()
    def predict(self, batch: Iterable[object]) -> List[str]:
        self.eval()
        texts = ["" if x is None else str(x) for x in batch]
        if not texts:
            return []
        logits = self.logits_for_texts(texts)
        idxs = torch.argmax(logits, dim=-1).cpu().tolist()
        names = self.label_names
        return [names[i] if 0 <= i < len(names) else names[0] for i in idxs]


class Model(NewsClassifier):
    """Alias expected by some evaluators / templates."""


def get_model() -> NewsClassifier:
    return NewsClassifier()


def save_checkpoint(
    path: str | Path,
    model: NewsClassifier,
    *,
    label_names: Sequence[str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(label_names) if label_names is not None else list(model.label_names)
    torch.save({"state_dict": model.state_dict(), "label_names": names}, path)
