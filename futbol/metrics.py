"""Bashorat sifatini o'lchash.

Ehtimolliklar massivi shakli (n, 3): ustunlar [P(uy g'alabasi), P(durang), P(mehmon g'alabasi)].
Natijalar: 0 = uy (H), 1 = durang (D), 2 = mehmon (A).

* accuracy   - eng katta ehtimollik berilgan natija necha foiz to'g'ri chiqdi (kattasi yaxshi)
* log_loss   - ishonch bilan xato qilishni qattiq jazolaydi (kichigi yaxshi)
* brier      - ehtimollik va haqiqat orasidagi kvadratik farq (kichigi yaxshi)
* rps        - Ranked Probability Score, futbol uchun standart o'lchov:
               H-D-A tartibini hisobga oladi (kichigi yaxshi)
"""

from __future__ import annotations

import numpy as np

OUTCOMES = np.array(["H", "D", "A"])


def encode(results) -> np.ndarray:
    results = np.asarray(results)
    return np.select([results == "H", results == "D"], [0, 1], 2)


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y))


def log_loss(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def rps(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    cum_diff = np.cumsum(probs, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum(cum_diff**2, axis=1) / 2))


def summary(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "n": len(y),
        "accuracy": accuracy(probs, y),
        "log_loss": log_loss(probs, y),
        "brier": brier(probs, y),
        "rps": rps(probs, y),
    }


def odds_to_probs(odds: np.ndarray) -> np.ndarray:
    """Bukmeker koeffitsiyentlarini marjasiz ehtimolliklarga aylantiradi."""
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)
