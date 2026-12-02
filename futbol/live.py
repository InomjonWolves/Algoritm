"""O'yin davomida (jonli) ehtimolliklar.

G'oya: o'yin boshida model har bir jamoa 90+ daqiqada nechta gol urishini kutadi (lambda).
O'yin ketayotganda qolgan vaqtga mos ulushi qoladi: qolgan gollar ~ Poisson(lambda * qolgan_ulush).
Yakuniy hisob = joriy hisob + qolgan gollar.

Soddalashtirishlar (keyinchalik yaxshilash mumkin): qizil kartochkalar, jamoaning hisobga qarab
o'yin uslubini o'zgartirishi va o'yin oxirida gollar ko'payishi hisobga olinmaydi.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import poisson

MATCH_MINUTES = 95.0  # 90 daqiqa + o'rtacha qo'shilgan vaqt


def hda(lh: float, la: float, gh: int = 0, ga: int = 0, max_goals: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Qolgan gollar Poisson(lh), Poisson(la) bo'lsa: [P(H), P(D), P(A)] va yakuniy hisob matritsasi."""
    g = np.arange(max_goals + 1)
    rest = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    final = np.zeros((max_goals + 1 + gh, max_goals + 1 + ga))
    final[gh:, ga:] = rest
    final /= final.sum()
    return np.array([np.tril(final, -1).sum(), np.trace(final), np.triu(final, 1).sum()]), final


def implied_rates(p: np.ndarray, total: float) -> tuple[float, float]:
    """O'yin oldi [P(H), P(D), P(A)] ga aynan mos keladigan gol tezliklari (lh, la).

    Shu tufayli 0-daqiqadagi jonli bashorat o'yin oldi ansambl bashoratiga teng bo'ladi.
    total - boshlang'ich taxmin (Dixon-Coles kutilayotgan jami gollar).
    """
    target = np.asarray(p, dtype=float)

    def resid(x):
        q, _ = hda(np.exp(x[0]), np.exp(x[1]))
        return [q[0] - target[0], q[2] - target[2]]

    x0 = np.log([max(total * 0.5, 0.05)] * 2)
    res = least_squares(resid, x0, bounds=(np.log(0.02), np.log(8.0)), xtol=1e-10, ftol=1e-10)
    lh, la = np.exp(res.x)
    return float(lh), float(la)


def inplay(lh: float, la: float, minute: float, gh: int, ga: int) -> dict:
    """Joriy hisob va daqiqadan kelib chiqib jonli bashorat."""
    left = max(MATCH_MINUTES - minute, 0.0) / MATCH_MINUTES
    rh, ra = lh * left, la * left
    probs, final = hda(rh, ra, gh, ga)
    p_any = 1.0 - np.exp(-(rh + ra))
    next_goal = (rh / (rh + ra) * p_any, 1.0 - p_any, ra / (rh + ra) * p_any) if rh + ra > 0 else (0.0, 1.0, 0.0)
    top = sorted(((final[i, j], i, j) for i in range(final.shape[0]) for j in range(final.shape[1])), reverse=True)[:5]
    return {
        "probs": probs,
        "remaining_xg": (rh, ra),
        "next_goal": np.array(next_goal),  # [uy jamoasi, gol bo'lmaydi, mehmon]
        "top_scores": [(i, j, q) for q, i, j in top],
    }
