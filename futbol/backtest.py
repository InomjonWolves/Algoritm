"""Walk-forward backtest: modelni o'tmishda "jonli" sinash.

Har bir davr (masalan 30 kun) uchun model faqat shu davrdan OLDINGI o'yinlarda o'qitiladi,
keyin shu davr o'yinlari bashorat qilinadi. Bu kelajakdan ma'lumot sizib chiqishining
(data leakage) oldini oladi - bashorat modellaridagi eng ko'p uchraydigan xato.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import metrics
from .elo import EloModel, OrderedLogit
from .poisson import DixonColes


def is_international(df: pd.DataFrame) -> bool:
    return "Friendly" in set(df["tournament"])


def elo_for(df: pd.DataFrame) -> EloModel:
    """Klub ligalari uchun bitta K, terma jamoalar uchun turnir muhimligiga qarab K."""
    if is_international(df):
        return EloModel(home_adv=100.0)
    return EloModel(home_adv=60.0, k_override=20.0)


def dc_for(df: pd.DataFrame) -> DixonColes:
    """Parametrlar test davridan OLDINGI yillardagi backtestda tanlangan.

    * Terma jamoalar yiliga ~10 ta o'yin o'ynaydi, shuning uchun eski o'yinlar sekin "unutiladi"
      (2018-2021 davrida tanlangan).
    * Klublar haftasiga o'ynaydi, tarkib tez o'zgaradi: yarim yemirilish ~8 oy, gollar bilan
      birga zarbalar ham hisobga olinadi (top-5 liga + Championship, 2016-2021 davrida tanlangan).
    """
    if is_international(df):
        return DixonColes(xi=0.0006, l2=0.1)
    return DixonColes(xi=0.0028, l2=1.0, shot_weight=0.4)


def default_schedule(df: pd.DataFrame) -> tuple[int, float]:
    """(qayta o'qitish oralig'i kunlarda, o'qitish oynasi yillarda)."""
    return (30, 8.0) if is_international(df) else (7, 5.0)


def backtest(
    df: pd.DataFrame,
    start,
    end=None,
    refit_days: int | None = None,
    train_years: float | None = None,
    ensemble_weight: float = 0.5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Bitta musobaqa (terma jamoalar bazasi yoki bitta liga) uchun walk-forward backtest."""
    default_refit, default_years = default_schedule(df)
    refit_days = refit_days or default_refit
    train_years = train_years or default_years
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else df["date"].max() + pd.Timedelta(days=1)

    y_all = metrics.encode(df["result"])
    elo_diffs = elo_for(df).run(df)  # har bir o'yin OLDIDAGI farq
    dc = dc_for(df)

    test_mask = (df["date"] >= start) & (df["date"] < end)
    out = df[test_mask].copy()
    p_elo = np.zeros((len(out), 3))
    p_dc = np.zeros((len(out), 3))
    p_base = np.zeros((len(out), 3))

    period_starts = pd.date_range(start, end, freq=f"{refit_days}D")
    for k, t0 in enumerate(period_starts):
        t1 = min(t0 + pd.Timedelta(days=refit_days), end)
        in_period = ((out["date"] >= t0) & (out["date"] < t1)).to_numpy()
        if not in_period.any():
            continue
        train_mask = ((df["date"] < t0) & (df["date"] >= t0 - pd.Timedelta(days=int(365.25 * train_years)))).to_numpy()
        train = df[train_mask]
        chunk = out[in_period]

        calib = OrderedLogit().fit(elo_diffs[train_mask], y_all[train_mask])
        p_elo[in_period] = calib.predict(elo_diffs[test_mask.to_numpy()][in_period])

        dc.fit(train, ref_date=t0)
        p_dc[in_period] = dc.predict(chunk)

        p_base[in_period] = np.bincount(y_all[train_mask], minlength=3) / train_mask.sum()
        if verbose and sys.stdout.isatty():
            print(f"\r  davr {k + 1}/{len(period_starts)}  ({t0.date()})", end="", flush=True)
    if verbose and sys.stdout.isatty():
        print()

    for name, p in [("base", p_base), ("elo", p_elo), ("dc", p_dc)]:
        out[[f"{name}_H", f"{name}_D", f"{name}_A"]] = p
    p_ens = ensemble_weight * p_elo + (1 - ensemble_weight) * p_dc
    out[["ens_H", "ens_D", "ens_A"]] = p_ens
    if {"odds_h", "odds_d", "odds_a"} <= set(out.columns):
        odds = out[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
        ok = np.all(np.isfinite(odds) & (odds > 1), axis=1)
        p_book = np.full((len(out), 3), np.nan)
        p_book[ok] = metrics.odds_to_probs(odds[ok])
        out[["book_H", "book_D", "book_A"]] = p_book
    return out


def backtest_leagues(df: pd.DataFrame, start, end=None, verbose: bool = True, **kwargs) -> pd.DataFrame:
    """Klub ma'lumotida har bir liga alohida modellanadi (jamoalar ligalar aro o'ynamaydi)."""
    if is_international(df) or df["tournament"].nunique() == 1:
        return backtest(df, start, end, verbose=verbose, **kwargs)
    outs = []
    for league, part in df.groupby("tournament", sort=False):
        if verbose:
            print(f"  {league}...", flush=True)
        part = part.reset_index(drop=True)
        if (part["date"] >= pd.Timestamp(start)).any():
            outs.append(backtest(part, start, end, verbose=False, **kwargs))
    return pd.concat(outs, ignore_index=True)


MODEL_NAMES = {
    "base": "Bazaviy (faqat natijalar chastotasi)",
    "elo": "Elo + tartiblangan logit",
    "dc": "Dixon-Coles Poisson",
    "ens": "Ansambl (Elo + Dixon-Coles)",
    "book": "Bukmeker (taqqoslash uchun)",
}


def report(out: pd.DataFrame, mask=None) -> pd.DataFrame:
    """Barcha modellar AYNI o'yinlarda solishtiriladi (koeffitsiyenti yo'q o'yinlar chiqarib tashlanadi)."""
    sub = out if mask is None else out[mask]
    keys = [k for k in MODEL_NAMES if {f"{k}_H", f"{k}_D", f"{k}_A"} <= set(sub.columns)]
    probs = {k: sub[[f"{k}_H", f"{k}_D", f"{k}_A"]].to_numpy(float) for k in keys}
    ok = np.all([np.all(np.isfinite(p), axis=1) for p in probs.values()], axis=0)
    y = metrics.encode(sub["result"].to_numpy()[ok])
    table = pd.DataFrame({MODEL_NAMES[k]: metrics.summary(probs[k][ok], y) for k in keys}).T
    table["n"] = table["n"].astype(int)
    return table


def value_bets(out: pd.DataFrame, model: str = "ens", edge: float = 0.05) -> dict[str, float]:
    """Model bukmekerdan yaxshiroqmi? Eng qattiq tekshiruv - pul tikish simulyatsiyasi.

    Model ehtimolligi * koeffitsiyent > 1 + edge bo'lgan natijaga 1 birlik tikiladi
    (bir o'yinda ko'pi bilan bitta tikish). ROI musbat bo'lishi uchun model bozor bilmagan
    narsani bilishi kerak. Ko'pchilik modellarda ROI manfiy chiqadi - bu normal holat.
    """
    if not {"odds_h", "odds_d", "odds_a"} <= set(out.columns):
        return {}
    p = out[[f"{model}_H", f"{model}_D", f"{model}_A"]].to_numpy(float)
    odds = out[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
    ok = np.all(np.isfinite(odds) & (odds > 1), axis=1)
    p, odds, y = p[ok], odds[ok], metrics.encode(out["result"].to_numpy()[ok])
    ev = p * odds - 1
    pick = ev.argmax(axis=1)
    bet = ev[np.arange(len(pick)), pick] > edge
    won = bet & (pick == y)
    profit = np.where(won, odds[np.arange(len(pick)), pick] - 1, -1.0)[bet].sum()
    n = int(bet.sum())
    return {"bets": n, "won": int(won.sum()), "profit": float(profit), "roi": float(profit / n) if n else 0.0}
