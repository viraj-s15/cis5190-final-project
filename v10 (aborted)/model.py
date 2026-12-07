"""v8: Same as v7 but it also drops words with numbers in them, cos the leaderboard only gives us the headline words now"""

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


def simple_tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return [t for t in text.split() if t]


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


def texts_to_word_bag(
    texts: list[str],
    num_buckets: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_ids: list[int] = []
    offsets: list[int] = []
    cursor = 0
    for text in texts:
        offsets.append(cursor)
        tokens = simple_tokenize(text)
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
    """Return log-probs for alpha * logreg + (1-alpha) * MLP probabilities."""
    alpha = min(max(float(alpha), 0.0), 1.0)
    if alpha == 0.0:
        return F.log_softmax(b, dim=-1)
    if alpha == 1.0:
        return F.log_softmax(a, dim=-1)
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
        weights_path: str | None = None,
    ) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.mlp_buckets = int(mlp_buckets)
        self.num_classes = int(num_classes)
        self.use_char = bool(use_char)

        self.logreg_embedding = nn.EmbeddingBag(self.num_buckets, self.num_classes, mode="mean")
        self.struct_linear = nn.Linear(STRUCT_DIM, self.num_classes)
        self.logreg_bias = nn.Parameter(torch.zeros(self.num_classes))

        self.mlp_embedding = nn.EmbeddingBag(self.mlp_buckets, embed_dim, mode="mean")
        self.mlp_fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_classes),
        )
        # Start balanced; tune_mix selects among nearby weights on validation accuracy.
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
    ) -> torch.Tensor:
        return (
            self.logreg_embedding(token_ids, offsets)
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
        struct_feats: torch.Tensor,
        word_ids: torch.Tensor,
        word_offsets: torch.Tensor,
    ) -> torch.Tensor:
        a = self.logreg_logits(ngram_ids, ngram_offsets, struct_feats)
        b = self.mlp_logits(word_ids, word_offsets)
        return mix_probs(a, b, float(self.mix_logreg_weight))

    def branch_logits_for_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        # done here and not in preprocess.py cos train_version copies src/preprocess.py over it
        texts = [headline_words(t) for t in texts]
        device = self.logreg_bias.device
        ngram_ids, ngram_offsets = texts_to_bag(texts, self.num_buckets, use_char=self.use_char)
        word_ids, word_offsets = texts_to_word_bag(texts, self.mlp_buckets)
        struct = texts_to_struct(texts)
        a = self.logreg_logits(ngram_ids.to(device), ngram_offsets.to(device), struct.to(device))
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
        """Select the branch weight with best validation accuracy near an even mix."""
        self.eval()
        if not texts:
            return {
                "alpha": float(self.mix_logreg_weight),
                "logreg_acc": 0.0,
                "mlp_acc": 0.0,
                "mix_acc": 0.0,
            }
        device = self.logreg_bias.device
        chunks_a: list[torch.Tensor] = []
        chunks_b: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            a, b = self.branch_logits_for_texts(texts[start : start + batch_size])
            chunks_a.append(a)
            chunks_b.append(b)
        a, b = torch.cat(chunks_a), torch.cat(chunks_b)
        targets = targets.to(device)
        best_alpha, best_acc = 0.5, -1.0
        for step in range(3, 8):
            alpha = step / 10.0
            acc = float((mix_probs(a, b, alpha).argmax(-1) == targets).float().mean())
            if acc > best_acc:
                best_alpha, best_acc = alpha, acc
        self.mix_logreg_weight.fill_(best_alpha)
        return {
            "alpha": best_alpha,
            "logreg_acc": float((a.argmax(-1) == targets).float().mean()),
            "mlp_acc": float((b.argmax(-1) == targets).float().mean()),
            "mix_acc": float((mix_probs(a, b, best_alpha).argmax(-1) == targets).float().mean()),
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
