"""v9: v8 headline words, plus stemmed prefixed n-grams, a weighted bag, and a val-tuned mix.

Word unigrams, bigrams, and trigrams are hashed apart from character grams and
given more of the logreg bag. Stopwords stay (set drop_stopwords=True to ablate).
After training, tune_mix picks how much of the logreg vs the MLP to keep.
"""

import hashlib
import math
import re
from pathlib import Path
from urllib.parse import unquote

import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ("FoxNews", "NBC")

_WORD_RE = re.compile(r"[a-z0-9]+")
_ID_RE = re.compile(r"-(ncna|rcna)(\d+)$")
_YEAR_RE = re.compile(r"20[12]\d")

STRUCT_DIM = 5
# each word gram counts this many times a character gram, before the bag is re-normalized
WORD_WEIGHT = 3.0

# kept by default; drop_stopwords is only an ablation switch
_STOP = frozenset(
    """
    a an the of and or to for in on at by from with as is are was were be been being
    it this that these those his her their its our your you we they he she i
    not no nor but if than then so about into over after before up down out off
    """.split()
)


def _stable_hash(token: str, num_buckets: int) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % num_buckets


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Porter measure: vowel-consonant pairs in the stem."""
    n = 0
    i = 0
    length = len(stem)
    while i < length and _is_consonant(stem, i):
        i += 1
    while True:
        while i < length and not _is_consonant(stem, i):
            i += 1
        if i >= length:
            return n
        n += 1
        while i < length and _is_consonant(stem, i):
            i += 1
        if i >= length:
            return n


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(stem: str) -> bool:
    return len(stem) >= 2 and stem[-1] == stem[-2] and _is_consonant(stem, len(stem) - 1)


def _ends_cvc(stem: str) -> bool:
    if len(stem) < 3:
        return False
    return (
        _is_consonant(stem, len(stem) - 1)
        and not _is_consonant(stem, len(stem) - 2)
        and _is_consonant(stem, len(stem) - 3)
        and stem[-1] not in "wxy"
    )


_STEP2 = (
    ("ational", "ate"),
    ("tional", "tion"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("izer", "ize"),
    ("abli", "able"),
    ("alli", "al"),
    ("entli", "ent"),
    ("eli", "e"),
    ("ousli", "ous"),
    ("ization", "ize"),
    ("ation", "ate"),
    ("ator", "ate"),
    ("alism", "al"),
    ("iveness", "ive"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("aliti", "al"),
    ("iviti", "ive"),
    ("biliti", "ble"),
)
_STEP3 = (
    ("icate", "ic"),
    ("ative", ""),
    ("alize", "al"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ful", ""),
    ("ness", ""),
)
_STEP4 = (
    "ement",
    "ance",
    "ence",
    "able",
    "ible",
    "ment",
    "ent",
    "ism",
    "ate",
    "iti",
    "ous",
    "ive",
    "ize",
    "ion",
    "ant",
    "al",
    "er",
    "ic",
    "ou",
)


def _replace_suffix(word: str, suffix: str, repl: str, min_measure: int) -> str | None:
    if not word.endswith(suffix):
        return None
    stem = word[: -len(suffix)]
    if _measure(stem) <= min_measure:
        return None
    return stem + repl


def porter_stem(word: str) -> str:
    """Porter stemmer. Short tokens are left alone."""
    if len(word) <= 2 or not word.isalpha():
        return word

    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    step1b_extra = False
    if word.endswith("eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            word = stem + "ee"
    elif word.endswith("ed") and _has_vowel(word[:-2]):
        word = word[:-2]
        step1b_extra = True
    elif word.endswith("ing") and _has_vowel(word[:-3]):
        word = word[:-3]
        step1b_extra = True
    if step1b_extra:
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _ends_double_consonant(word) and word[-1] not in "lsz":
            word = word[:-1]
        elif _measure(word) == 1 and _ends_cvc(word):
            word += "e"

    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    for suffix, repl in _STEP2:
        replaced = _replace_suffix(word, suffix, repl, 0)
        if replaced is not None:
            word = replaced
            break

    for suffix, repl in _STEP3:
        replaced = _replace_suffix(word, suffix, repl, 0)
        if replaced is not None:
            word = replaced
            break

    for suffix in _STEP4:
        if not word.endswith(suffix):
            continue
        stem = word[: -len(suffix)]
        if suffix == "ion" and (not stem or stem[-1] not in "st"):
            continue
        if _measure(stem) > 1:
            word = stem
            break

    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem
    if _ends_double_consonant(word) and word.endswith("l") and _measure(word) > 1:
        word = word[:-1]
    return word


def content_tokens(text: str, *, drop_stopwords: bool = False) -> list[str]:
    text = (text or "").lower()
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        if drop_stopwords and word in _STOP:
            continue
        tokens.append(porter_stem(word))
    return tokens


def extract_ngrams(
    text: str,
    *,
    use_char: bool = True,
    drop_stopwords: bool = False,
) -> tuple[list[str], list[float]]:
    """Prefixed grams and raw weights. Word grams outweigh character grams."""
    words = content_tokens(text, drop_stopwords=drop_stopwords)
    grams: list[str] = [f"w:{w}" for w in words]
    weights: list[float] = [WORD_WEIGHT] * len(words)
    grams.extend(f"b:{a}_{b}" for a, b in zip(words, words[1:]))
    weights.extend([WORD_WEIGHT] * (len(words) - 1 if len(words) > 1 else 0))
    if len(words) > 2:
        grams.extend(f"t:{a}_{b}_{c}" for a, b, c in zip(words, words[1:], words[2:]))
        weights.extend([WORD_WEIGHT] * (len(words) - 2))
    if use_char:
        for word in words:
            padded = f" {word} "
            for n in range(2, 6):
                if len(padded) < n:
                    continue
                pieces = [padded[i : i + n] for i in range(len(padded) - n + 1)]
                grams.extend(f"c:{piece}" for piece in pieces)
                weights.extend([1.0] * len(pieces))
    return grams, weights


def structural_features(path: str) -> list[float]:
    path = (path or "").lower().strip()
    segments = [s for s in path.split("/") if s]
    slug = segments[-1] if segments else ""
    clean_slug = _ID_RE.sub("", slug)
    words = [w for w in clean_slug.split("-") if w]
    return [
        float(len(segments)) / 5.0,
        1.0 if _ID_RE.search(slug) else 0.0,
        1.0 if (segments and segments[0] == "select") else 0.0,
        math.log1p(len(words)) / 3.0,
        1.0 if _YEAR_RE.search(clean_slug) else 0.0,
    ]


def texts_to_bag(
    texts: list[str],
    num_buckets: int,
    *,
    use_char: bool = True,
    drop_stopwords: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hashed grams. Weights are normalized per headline so the bag stays a weighted mean."""
    all_ids: list[int] = []
    all_weights: list[float] = []
    offsets: list[int] = []
    cursor = 0
    for text in texts:
        offsets.append(cursor)
        grams, raw = extract_ngrams(text, use_char=use_char, drop_stopwords=drop_stopwords)
        if not grams:
            all_ids.append(0)
            all_weights.append(0.0)
            cursor += 1
            continue
        total = sum(raw) or 1.0
        all_ids.extend(_stable_hash(g, num_buckets) for g in grams)
        all_weights.extend(w / total for w in raw)
        cursor += len(grams)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(all_weights, dtype=torch.float32),
    )


def texts_to_word_bag(
    texts: list[str],
    num_buckets: int,
    *,
    drop_stopwords: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_ids: list[int] = []
    offsets: list[int] = []
    cursor = 0
    for text in texts:
        offsets.append(cursor)
        tokens = content_tokens(text, drop_stopwords=drop_stopwords)
        ids = [_stable_hash(tok, num_buckets) for tok in tokens] or [0]
        all_ids.extend(ids)
        cursor += len(ids)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


def texts_to_struct(texts: list[str]) -> torch.Tensor:
    return torch.tensor([structural_features(t) for t in texts], dtype=torch.float32)


# same as what the new eval script does, last part only and no words with numbers
def headline_words(path: str) -> str:
    segments = [s for s in (path or "").split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return "-".join(words)


def mix_probs(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Log-probs of alpha * softmax(a) + (1 - alpha) * softmax(b). alpha is the logreg share."""
    if alpha >= 1.0:
        return F.log_softmax(a, dim=-1)
    if alpha <= 0.0:
        return F.log_softmax(b, dim=-1)
    stacked = torch.stack(
        [
            F.log_softmax(a, dim=-1) + math.log(alpha),
            F.log_softmax(b, dim=-1) + math.log(1.0 - alpha),
        ]
    )
    return torch.logsumexp(stacked, dim=0)


class NewsClassifier(nn.Module):
    """Ensemble leaderboard entry: ``predict(batch)`` -> FoxNews/NBC labels."""

    def __init__(
        self,
        num_buckets: int = 200_000,
        mlp_buckets: int = 50_000,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 2,
        use_char: bool = True,
        drop_stopwords: bool = False,
        weights_path: str | None = None,
    ) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.mlp_buckets = int(mlp_buckets)
        self.num_classes = int(num_classes)
        self.use_char = bool(use_char)
        self.drop_stopwords = bool(drop_stopwords)

        # sum + per-example normalized weights == weighted mean, without logit scale depending on length
        self.logreg_embedding = nn.EmbeddingBag(self.num_buckets, self.num_classes, mode="sum")
        self.struct_linear = nn.Linear(STRUCT_DIM, self.num_classes)
        self.logreg_bias = nn.Parameter(torch.zeros(self.num_classes))

        self.mlp_embedding = nn.EmbeddingBag(self.mlp_buckets, embed_dim, mode="mean")
        self.mlp_fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )
        # share of the logreg branch; tune_mix overwrites this on the val split
        self.register_buffer("mix_logreg_weight", torch.tensor(0.5))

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

    def logreg_logits(
        self,
        token_ids: torch.Tensor,
        offsets: torch.Tensor,
        struct_feats: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.logreg_embedding(token_ids, offsets, per_sample_weights=weights)
            + self.struct_linear(struct_feats)
            + self.logreg_bias
        )

    def mlp_logits(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.mlp_embedding(token_ids, offsets)
        return self.mlp_fc(x)

    def forward(
        self,
        ngram_ids: torch.Tensor,
        ngram_offsets: torch.Tensor,
        ngram_weights: torch.Tensor,
        struct_feats: torch.Tensor,
        word_ids: torch.Tensor,
        word_offsets: torch.Tensor,
    ) -> torch.Tensor:
        a = self.logreg_logits(ngram_ids, ngram_offsets, struct_feats, ngram_weights)
        b = self.mlp_logits(word_ids, word_offsets)
        return mix_probs(a, b, float(self.mix_logreg_weight))

    def branch_logits_for_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        # done here and not in preprocess.py cos train_version copies src/preprocess.py over it
        texts = [headline_words(t) for t in texts]
        device = self.logreg_bias.device
        ngram_ids, ngram_offsets, ngram_weights = texts_to_bag(
            texts,
            self.num_buckets,
            use_char=self.use_char,
            drop_stopwords=self.drop_stopwords,
        )
        word_ids, word_offsets = texts_to_word_bag(
            texts, self.mlp_buckets, drop_stopwords=self.drop_stopwords
        )
        struct = texts_to_struct(texts)
        a = self.logreg_logits(
            ngram_ids.to(device),
            ngram_offsets.to(device),
            struct.to(device),
            ngram_weights.to(device),
        )
        b = self.mlp_logits(word_ids.to(device), word_offsets.to(device))
        return a, b

    def logits_for_texts(self, texts: list[str]) -> torch.Tensor:
        a, b = self.branch_logits_for_texts(texts)
        return mix_probs(a, b, float(self.mix_logreg_weight))

    @torch.no_grad()
    def tune_mix(
        self,
        texts: list[str],
        targets: torch.Tensor,
        batch_size: int = 64,
    ) -> dict[str, float]:
        """Pick the logreg share (0, 0.1, ..., 1) with the best val accuracy. Ties go to the logreg."""
        self.eval()
        if not texts:
            return {"alpha": float(self.mix_logreg_weight), "logreg_acc": 0.0, "mlp_acc": 0.0, "mix_acc": 0.0}
        device = self.logreg_bias.device
        chunks_a: list[torch.Tensor] = []
        chunks_b: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            a, b = self.branch_logits_for_texts(texts[start : start + batch_size])
            chunks_a.append(a)
            chunks_b.append(b)
        a = torch.cat(chunks_a)
        b = torch.cat(chunks_b)
        targets = targets.to(device)

        def acc_of(logits: torch.Tensor) -> float:
            return float((logits.argmax(-1) == targets).sum().item()) / len(targets)

        logreg_acc = acc_of(a)
        mlp_acc = acc_of(b)
        best_alpha = 1.0
        best_acc = -1.0
        for step in range(0, 11):
            alpha = step / 10.0
            acc = acc_of(mix_probs(a, b, alpha))
            if acc >= best_acc:
                best_acc = acc
                best_alpha = alpha
        self.mix_logreg_weight.fill_(best_alpha)
        return {
            "alpha": best_alpha,
            "logreg_acc": logreg_acc,
            "mlp_acc": mlp_acc,
            "mix_acc": best_acc,
        }

    def param_groups(self, logreg_lr: float, mlp_lr: float) -> list[dict]:
        logreg = [self.logreg_embedding, self.struct_linear]
        logreg_params = [p for m in logreg for p in m.parameters()] + [self.logreg_bias]
        mlp_params = [*self.mlp_embedding.parameters(), *self.mlp_fc.parameters()]
        return [
            {"params": logreg_params, "lr": logreg_lr},
            {"params": mlp_params, "lr": mlp_lr},
        ]

    def loss_for_texts(
        self, texts: list[str], targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.branch_logits_for_texts(texts)
        loss = 0.5 * (F.cross_entropy(a, targets) + F.cross_entropy(b, targets))
        return loss, mix_probs(a, b, float(self.mix_logreg_weight))

    @torch.no_grad()
    def predict(self, batch: list[object]) -> list[str]:
        self.eval()
        texts = ["" if x is None else str(x) for x in batch]
        if not texts:
            return []
        logits = self.logits_for_texts(texts)
        idxs = torch.argmax(logits, dim=-1).cpu().tolist()
        names = self.label_names
        return [names[i] if 0 <= i < len(names) else names[0] for i in idxs]


class Model(NewsClassifier):
    """ """


def get_model() -> NewsClassifier:
    return NewsClassifier()


def save_checkpoint(
    path: str | Path,
    model: NewsClassifier,
    *,
    label_names: list[str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(label_names) if label_names is not None else list(model.label_names)
    torch.save({"state_dict": model.state_dict(), "label_names": names}, path)
