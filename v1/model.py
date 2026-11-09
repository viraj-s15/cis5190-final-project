"""Hashed n-gram embedding + logistic regression for Project B.

Each URL path is turned into word (1-2) and character (2-5) n-grams, hashed into a
fixed number of buckets (hashing trick), then scored with a linear classifier
(``EmbeddingBag`` sum -> 2 logits). That is multinomial logistic regression on a
basic hashed bag-of-ngrams embedding — a pure ``torch`` module so ``model.pt``
loads under the leaderboard's ``weights_only`` ``torch.load``.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn

LABELS = ("FoxNews", "NBC")  # alphabetical; index 0 / 1

_WORD_RE = re.compile(r"[a-z0-9]+")


def _stable_hash(token: str, num_buckets: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % num_buckets


def extract_ngrams(text: str, *, use_char: bool = True) -> list[str]:
    """Word unigrams/bigrams and optional char_wb 2–5 grams, matching the TF-IDF view."""
    text = (text or "").lower()
    words = _WORD_RE.findall(text)
    grams: list[str] = []
    grams.extend(words)
    grams.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
    if use_char:
        # char_wb: pad each whitespace-separated chunk (URL uses / and - as breaks)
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


def texts_to_bag(
    texts: Sequence[str],
    num_buckets: int,
    *,
    use_char: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten hashed n-gram ids + EmbeddingBag offsets for a batch of texts."""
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
        # Sum of per-ngram class weights == linear model on hashed bag features.
        self.embedding = nn.EmbeddingBag(self.num_buckets, self.num_classes, mode="sum")
        self.bias = nn.Parameter(torch.zeros(self.num_classes))
        self.label_names: list[str] = list(LABELS)
        # Optional local convenience load; the evaluator loads via load_state_dict.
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

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids, offsets) + self.bias

    def logits_for_texts(self, texts: Sequence[str]) -> torch.Tensor:
        token_ids, offsets = texts_to_bag(
            texts, self.num_buckets, use_char=self.use_char
        )
        token_ids = token_ids.to(self.bias.device)
        offsets = offsets.to(self.bias.device)
        return self.forward(token_ids, offsets)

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
    path: str | object,
    model: NewsClassifier,
    *,
    label_names: Sequence[str] | None = None,
) -> None:
    """Save a weights-only-friendly checkpoint (state_dict wrapper)."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(label_names) if label_names is not None else list(model.label_names)
    torch.save({"state_dict": model.state_dict(), "label_names": names}, path)
