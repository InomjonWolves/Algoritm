"""Dixon-Coles (1997) Poisson modeli.

G'oya: har bir jamoaning hujum kuchi va himoya zaifligi bor. Kutilayotgan gollar:

    uy golllari     ~ Poisson( exp(mu + uy_ustunligi + hujum[uy]     + himoya[mehmon]) )
    mehmon gollari  ~ Poisson( exp(mu               + hujum[mehmon] + himoya[uy]) )

* Yaqindagi o'yinlar muhimroq: har bir o'yin og'irligi exp(-xi * necha_kun_oldin).
* L2 jarima: kam o'yin o'tkazgan jamoalar o'rtachaga yaqin qoladi (haddan tashqari moslashmaslik).
* rho: 0:0, 1:0, 0:1, 1:1 kabi kam golli hisoblar uchun Dixon-Coles tuzatmasi.
* shot_weight > 0 bo'lsa (klub ligalari), haqiqiy gollar o'rniga gollar va zarbalardan
  hisoblangan "taxminiy xG" aralashmasi ishlatiladi. Gol tasodifiy bo'lishi mumkin,
  zarbalar soni esa jamoa kuchini barqarorroq ko'rsatadi.

Natijada har bir aniq hisob (2:1, 0:0, ...) ehtimolligi chiqadi, undan G'/D/M ehtimolliklari.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson


class DixonColes:
    def __init__(
        self,
        xi: float = 0.0019,  # yarim yemirilish ~ 1 yil
        l2: float = 1.0,
        friendly_weight: float = 1.0,
        shot_weight: float = 0.0,
        max_goals: int = 10,
    ):
        self.xi = xi
        self.l2 = l2
        self.friendly_weight = friendly_weight
        self.shot_weight = shot_weight
        self.max_goals = max_goals
        self.shot_coef = (0.0, 0.0)
        self.teams: dict[str, int] = {}
        self.mu = 0.0
        self.home = 0.0
        self.rho = 0.0
        self.att = np.zeros(0)
        self.dfn = np.zeros(0)

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, ref_date=None) -> "DixonColes":
        ref_date = pd.Timestamp(ref_date) if ref_date is not None else df["date"].max()
        teams = pd.unique(pd.concat([df["home"], df["away"]]))
        self.teams = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        h = df["home"].map(self.teams).to_numpy()
        a = df["away"].map(self.teams).to_numpy()
        yh = df["hg"].to_numpy(float)
        ya = df["ag"].to_numpy(float)
        not_neutral = (~df["neutral"].to_numpy(bool)).astype(float)
        days = (ref_date - df["date"]).dt.days.to_numpy(float)
        w = np.exp(-self.xi * np.maximum(days, 0.0))
        if self.friendly_weight != 1.0:
            w = w * np.where(df["tournament"].to_numpy() == "Friendly", self.friendly_weight, 1.0)
        th, ta = self._targets(df, yh, ya)

        def unpack(p):
            return p[0], p[1], p[2 : 2 + n], p[2 + n :]

        def nll_grad(p):
            mu, home, att, dfn = unpack(p)
            log_lh = mu + home * not_neutral + att[h] + dfn[a]
            log_la = mu + att[a] + dfn[h]
            lh, la = np.exp(log_lh), np.exp(log_la)
            ll = np.sum(w * (th * log_lh - lh + ta * log_la - la))
            nll = -ll + self.l2 * (att @ att + dfn @ dfn)

            rh, ra = w * (th - lh), w * (ta - la)
            g_att = np.zeros(n)
            g_dfn = np.zeros(n)
            np.add.at(g_att, h, rh)
            np.add.at(g_att, a, ra)
            np.add.at(g_dfn, a, rh)
            np.add.at(g_dfn, h, ra)
            grad = np.concatenate(
                [[-(rh.sum() + ra.sum()), -(rh * not_neutral).sum()], -g_att + 2 * self.l2 * att, -g_dfn + 2 * self.l2 * dfn]
            )
            return nll, grad

        p0 = np.zeros(2 + 2 * n)
        p0[0] = np.log(max(np.average(np.concatenate([th, ta]), weights=np.concatenate([w, w])), 0.1))
        p0[1] = 0.25
        res = minimize(nll_grad, p0, jac=True, method="L-BFGS-B")
        self.mu, self.home, self.att, self.dfn = unpack(res.x)

        # rho ni alohida, qolgan parametrlar qotirilgan holda baholaymiz.
        lh = np.exp(self.mu + self.home * not_neutral + self.att[h] + self.dfn[a])
        la = np.exp(self.mu + self.att[a] + self.dfn[h])
        low = (yh <= 1) & (ya <= 1)

        def neg_tau_ll(rho):
            tau = _tau(yh[low], ya[low], lh[low], la[low], rho)
            if np.any(tau <= 0):
                return np.inf
            return -np.sum(w[low] * np.log(tau))

        self.rho = minimize_scalar(neg_tau_ll, bounds=(-0.2, 0.2), method="bounded").x
        return self

    def _targets(self, df: pd.DataFrame, yh: np.ndarray, ya: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gollar va zarbalardan taxminiy xG aralashmasi (zarba ma'lumoti bo'lmasa - faqat gollar)."""
        if not self.shot_weight or not {"hs", "as_", "hst", "ast"} <= set(df.columns):
            return yh, ya
        sot = np.concatenate([df["hst"].to_numpy(float), df["ast"].to_numpy(float)])
        off = np.concatenate([df["hs"].to_numpy(float), df["as_"].to_numpy(float)]) - sot
        goals = np.concatenate([yh, ya])
        ok = np.isfinite(sot) & np.isfinite(off) & (off >= 0)
        if ok.sum() < 200:
            return yh, ya
        # gol ~ a * darvozaga_zarba + b * boshqa_zarba (eng kichik kvadratlar, ozod hadsiz)
        X = np.column_stack([sot[ok], off[ok]])
        self.shot_coef = tuple(np.clip(np.linalg.lstsq(X, goals[ok], rcond=None)[0], 0.0, None))
        xg = np.where(ok, self.shot_coef[0] * np.nan_to_num(sot) + self.shot_coef[1] * np.nan_to_num(off), goals)
        blend = (1 - self.shot_weight) * goals + self.shot_weight * xg
        return blend[: len(yh)], blend[len(yh) :]

    # -------------------------------------------------------------- predict
    def _team(self, team: str) -> tuple[float, float]:
        """(hujum, himoya zaifligi). Ma'lumoti yo'q jamoa o'rtacha deb olinadi."""
        i = self.teams.get(team)
        return (self.att[i], self.dfn[i]) if i is not None else (0.0, 0.0)

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        att_h, dfn_h = self._team(home)
        att_a, dfn_a = self._team(away)
        lh = np.exp(self.mu + (0.0 if neutral else self.home) + att_h + dfn_a)
        la = np.exp(self.mu + att_a + dfn_h)
        return float(lh), float(la)

    def score_matrix(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        """M[i, j] = P(uy jamoasi i ta, mehmon j ta gol uradi)."""
        lh, la = self.expected_goals(home, away, neutral)
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        m[0, 0] *= 1 - lh * la * self.rho
        m[0, 1] *= 1 + lh * self.rho
        m[1, 0] *= 1 + la * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum()

    def predict_one(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        m = self.score_matrix(home, away, neutral)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(r.home, r.away, bool(r.neutral)) for r in df.itertuples(index=False)])

    def ratings(self) -> pd.DataFrame:
        inv = {i: t for t, i in self.teams.items()}
        out = pd.DataFrame({"team": [inv[i] for i in range(len(inv))], "attack": self.att, "defence": -self.dfn})
        out["strength"] = out["attack"] + out["defence"]
        return out.sort_values("strength", ascending=False).reset_index(drop=True)


def _tau(x, y, lh, la, rho):
    return np.select(
        [(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)],
        [1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho],
        1.0,
    )
