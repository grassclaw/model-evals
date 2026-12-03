"""Deterministic zero-dependency classical baseline: TF-IDF + L2 Logistic Regression.

Provides a fast, zero-API-cost baseline on the exact same train/test split as hosted
System 1 models, including out-of-fold temperature calibration on the training split.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9_']+")


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def extract_features(text: str) -> Counter[str]:
    """Extract word unigrams/bigrams and character 3-5 grams (pure stdlib)."""
    lowered = " ".join(text.lower().split())
    counts: Counter[str] = Counter()
    words = _WORD_RE.findall(lowered)
    for w in words:
        counts[f"w:{w}"] += 1
    for i in range(len(words) - 1):
        counts[f"b:{words[i]}_{words[i + 1]}"] += 1
    padded = f" {lowered} "
    n_chars = len(padded)
    for n in (3, 4, 5):
        if n_chars >= n:
            for i in range(n_chars - n + 1):
                counts[f"c{n}:{padded[i : i + n]}"] += 1
    return counts


class TfidfLogRegBaseline:
    """Pure-Python sparse TF-IDF + L2-regularized logistic regression classifier."""

    def __init__(
        self,
        max_features: int = 6000,
        l2_lambda: float = 0.0005,
        epochs: int = 45,
        learning_rate: float = 0.8,
        seed: int = 20261202,
    ) -> None:
        self.max_features = max_features
        self.l2_lambda = l2_lambda
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.temperature: float = 1.0

    def _fit_vectorizer(self, texts: list[str]) -> list[dict[int, float]]:
        doc_freq: Counter[str] = Counter()
        raw_docs: list[Counter[str]] = []
        for text in texts:
            feats = extract_features(text)
            raw_docs.append(feats)
            for feat in feats:
                doc_freq[feat] += 1

        # Deterministic tie-breaking: descending doc frequency, then lexicographic feature name.
        ranked = sorted(doc_freq.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]
        self.vocab = {feat: idx for idx, (feat, _) in enumerate(ranked)}
        n_docs = len(texts)
        self.idf = [
            math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in ranked
        ]
        return [self._encode_counts(counts) for counts in raw_docs]

    def _encode_counts(self, counts: Counter[str]) -> dict[int, float]:
        vec: dict[int, float] = {}
        norm_sq = 0.0
        for feat, cnt in counts.items():
            idx = self.vocab.get(feat)
            if idx is not None:
                val = (1.0 + math.log(cnt)) * self.idf[idx]
                vec[idx] = val
                norm_sq += val * val
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in vec:
                vec[idx] *= inv_norm
        return vec

    def transform_one(self, text: str) -> dict[int, float]:
        return self._encode_counts(extract_features(text))

    def _fit_weights(
        self,
        vectors: list[dict[int, float]],
        labels: list[int],
        n_features: int,
        seed: int,
    ) -> tuple[list[float], float]:
        weights = [0.0] * n_features
        bias = 0.0
        n = len(vectors)
        order = list(range(n))
        rng = random.Random(seed)
        for epoch in range(self.epochs):
            rng.shuffle(order)
            lr = self.learning_rate / (1.0 + 0.08 * epoch)
            for idx in order:
                vec = vectors[idx]
                y = labels[idx]
                logit = bias + sum(weights[j] * v for j, v in vec.items())
                p = _sigmoid(logit)
                err = p - y
                bias -= lr * err
                for j, v in vec.items():
                    weights[j] -= lr * (err * v + self.l2_lambda * weights[j])
        return weights, bias

    def _calibrate_temperature(self, logits: list[float], labels: list[int]) -> float:
        """Fit a single positive scalar temperature T minimizing NLL via golden-section search."""
        eps = 1e-12

        def nll(temp: float) -> float:
            total = 0.0
            for z, y in zip(logits, labels):
                p = min(max(_sigmoid(z / temp), eps), 1.0 - eps)
                total -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
            return total / max(1, len(logits))

        lo, hi = 0.2, 5.0
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = nll(c)
        fd = nll(d)
        for _ in range(36):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = nll(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = nll(d)
        return (lo + hi) / 2.0

    def fit(self, texts: list[str], labels: list[int], calibrate_oof: bool = True) -> dict[str, Any]:
        """Train on labeled texts; optionally fit 5-fold out-of-fold temperature scaling."""
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and equal length")
        vectors = self._fit_vectorizer(texts)
        n_features = len(self.vocab)

        if calibrate_oof and len(texts) >= 20:
            folds = 5
            indices = list(range(len(texts)))
            rng = random.Random(self.seed + 17)
            rng.shuffle(indices)
            oof_logits: list[float] = []
            oof_labels: list[int] = []
            for f in range(folds):
                val_idx = set(indices[f::folds])
                tr_vecs = [vectors[i] for i in range(len(texts)) if i not in val_idx]
                tr_y = [labels[i] for i in range(len(texts)) if i not in val_idx]
                w_f, b_f = self._fit_weights(tr_vecs, tr_y, n_features, self.seed + f + 1)
                for i in sorted(val_idx):
                    vec = vectors[i]
                    oof_logits.append(b_f + sum(w_f[j] * v for j, v in vec.items()))
                    oof_labels.append(labels[i])
            self.temperature = self._calibrate_temperature(oof_logits, oof_labels)
        else:
            self.temperature = 1.0

        self.weights, self.bias = self._fit_weights(vectors, labels, n_features, self.seed)
        return {
            "n_train": len(texts),
            "vocab_size": n_features,
            "temperature": round(self.temperature, 6),
        }

    def predict_proba_one(self, text: str) -> float:
        """Deterministic positive-class probability P(y=1 | x)."""
        vec = self.transform_one(text)
        logit = self.bias + sum(self.weights[j] * v for j, v in vec.items())
        return _sigmoid(logit / self.temperature)
