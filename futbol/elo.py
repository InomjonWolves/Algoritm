"""Elo reyting modeli.

G'oya: har bir jamoaning bitta soni (reytingi) bor. G'alaba reytingni oshiradi, mag'lubiyat
kamaytiradi. Kuchli raqibni yutish ko'proq ball beradi, katta hisobdagi g'alaba ham ko'proq.
Bu eloratings.net (World Football Elo) usuliga asoslangan.

Reyting farqi o'zi ehtimollik emas. Uni G'alaba/Durang/Mag'lubiyat ehtimolliklariga
aylantirish uchun tartiblangan logistik regressiya (OrderedLogit) ishlatiladi; u o'tgan
o'yinlarda "shuncha reyting farqida qanchalik tez-tez durang bo'ladi" ni o'rganadi.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def tournament_k(tournament: str) -> float:
    """Turnir qanchalik muhim bo'lsa, natija reytingga shuncha ko'p ta'sir qiladi."""
    t = tournament.lower()
    if t == "fifa world cup":
        return 60.0
    if "qualification" in t:
        return 40.0
    if t in {
        "uefa euro",
        "copa américa",
        "african cup of nations",
        "afc asian cup",
        "gold cup",
        "confederations cup",
    }:
        return 50.0
    if "nations league" in t:
        return 40.0
    if t == "friendly":
        return 20.0
    return 30.0


def goal_diff_multiplier(gd: int) -> float:
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


class EloModel:
    def __init__(self, home_adv: float = 100.0, initial: float = 1500.0, k_override: float | None = None):
        self.home_adv = home_adv
        self.initial = initial
        self.k_override = k_override  # klub ligalari uchun bitta K (masalan 20)
        self.ratings: dict[str, float] = defaultdict(lambda: initial)
        self.games: dict[str, int] = defaultdict(int)

    def diff(self, home: str, away: str, neutral: bool) -> float:
        """O'yin oldidan uy jamoasi foydasiga reyting farqi (uy ustunligi bilan)."""
        return self.ratings[home] - self.ratings[away] + (0.0 if neutral else self.home_adv)

    def update(self, home: str, away: str, hg: int, ag: int, neutral: bool, tournament: str) -> float:
        d = self.diff(home, away, neutral)
        expected = 1.0 / (1.0 + 10.0 ** (-d / 400.0))
        actual = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        k = self.k_override if self.k_override is not None else tournament_k(tournament)
        delta = k * goal_diff_multiplier(hg - ag) * (actual - expected)
        self.ratings[home] += delta
        self.ratings[away] -= delta
        self.games[home] += 1
        self.games[away] += 1
        return d

    def run(self, df: pd.DataFrame) -> np.ndarray:
        """Barcha o'yinlarni xronologik tartibda o'tadi va har bir o'yin OLDIDAGI farqni qaytaradi.

        Farq o'yin natijasini bilmasdan hisoblanadi, shuning uchun kelajakdan ma'lumot sizmaydi.
        """
        diffs = np.empty(len(df))
        for i, row in enumerate(df.itertuples(index=False)):
            diffs[i] = self.update(row.home, row.away, row.hg, row.ag, row.neutral, row.tournament)
        return diffs

    def table(self, min_games: int = 0) -> pd.Series:
        s = pd.Series(dict(self.ratings), name="elo")
        games = pd.Series(dict(self.games))
        return s[games.reindex(s.index).fillna(0) >= min_games].sort_values(ascending=False)


class OrderedLogit:
    """Reyting farqi -> [P(H), P(D), P(A)].

    Yashirin kattalik z = b * x + shovqin. z past bo'lsa mehmon yutadi, o'rtacha bo'lsa durang,
    baland bo'lsa uy jamoasi yutadi. b va ikkita chegara maksimal o'xshashlik bilan topiladi.
    """

    def __init__(self, scale: float = 100.0):
        self.scale = scale
        self.params = np.array([1.0, -0.5, 0.5])  # b, chegara1, log(chegara2 - chegara1)

    @staticmethod
    def _probs(params: np.ndarray, x: np.ndarray) -> np.ndarray:
        b, t1, log_gap = params
        t2 = t1 + np.exp(log_gap)
        p_a = expit(t1 - b * x)
        p_ad = expit(t2 - b * x)
        return np.column_stack([1.0 - p_ad, p_ad - p_a, p_a])

    def fit(self, diffs: np.ndarray, y: np.ndarray) -> "OrderedLogit":
        x = np.asarray(diffs) / self.scale

        def nll(params):
            p = self._probs(params, x)[np.arange(len(y)), y]
            return -np.sum(np.log(np.clip(p, 1e-12, 1.0)))

        self.params = minimize(nll, self.params, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6}).x
        return self

    def predict(self, diffs) -> np.ndarray:
        return self._probs(self.params, np.atleast_1d(np.asarray(diffs, dtype=float)) / self.scale)
