"""Bashoratlar jurnali: o'yindan OLDIN bashoratni yozib qo'yish va keyin natija bilan solishtirish.

Modelga ishonishning eng halol yo'li shu: bashorat o'yindan oldin qulflanadi, natija chiqqach
hisoblanadi. Backtestda esa ma'lumot noto'g'ri sizib chiqishi (leakage) xavfi doim bor.

    python -m futbol predict Arsenal Chelsea --save     # bashoratni jurnalga yozadi
    python -m futbol track                              # natijalari chiqqanlarini baholaydi
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics

PATH = Path(__file__).resolve().parent.parent / "data" / "predictions.csv"
COLUMNS = ["made_at", "league", "home", "away", "neutral", "p_h", "p_d", "p_a", "xg_h", "xg_a", "top_score", "data_until"]
SETTLE_DAYS = 21  # bashoratdan keyin shuncha kun ichida o'ynalgan o'yin deb qaraladi


def log_prediction(row: dict, path: Path = PATH) -> None:
    """Bashoratni jurnalga qo'shadi. Bir xil o'yin uchun bir kunda ikkinchi marta yozilsa, yangilanadi."""
    new = pd.DataFrame([{c: row.get(c) for c in COLUMNS}])
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    if len(old):
        same = (old["league"] == row["league"]) & (old["home"] == row["home"]) & (old["away"] == row["away"]) \
            & (old["made_at"].astype(str).str[:10] == str(row["made_at"])[:10])
        old = old[~same]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)


def load(path: Path = PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, parse_dates=["made_at"])


def settle(preds: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Har bir bashoratga haqiqiy natijani (hg, ag, result, date) biriktiradi; topilmasa NaN.

    results: data.py formatidagi jadval (date, home, away, hg, ag, tournament).
    """
    out = preds.copy()
    out["hg"], out["ag"], out["played"] = np.nan, np.nan, pd.NaT
    for i, p in out.iterrows():
        r = results[(results["home"] == p["home"]) & (results["away"] == p["away"])]
        day = pd.Timestamp(p["made_at"]).normalize()
        r = r[(r["date"] >= day - pd.Timedelta(days=1)) & (r["date"] <= day + pd.Timedelta(days=SETTLE_DAYS))]
        if len(r):
            r = r.sort_values("date").iloc[0]
            out.loc[i, ["hg", "ag"]] = [r["hg"], r["ag"]]
            out.loc[i, "played"] = r["date"]
    out["result"] = np.select([out["hg"] > out["ag"], out["hg"] == out["ag"]], ["H", "D"], "A")
    out.loc[out["hg"].isna(), "result"] = None
    return out


def evaluate(settled: pd.DataFrame) -> dict[str, float]:
    done = settled[settled["result"].notna()]
    if done.empty:
        return {}
    p = done[["p_h", "p_d", "p_a"]].to_numpy(float)
    y = metrics.encode(done["result"].to_numpy())
    out = metrics.summary(p, y)
    out["exact_score"] = float(np.mean([f"{int(h)}:{int(a)}" == s for h, a, s in zip(done["hg"], done["ag"], done["top_score"])]))
    return out


def calibration(settled: pd.DataFrame, bins=(0.0, 0.2, 0.35, 0.5, 0.65, 1.0)) -> pd.DataFrame:
    """"Model X% desa, haqiqatda X% chiqdimi?" Barcha (o'yin, natija) juftliklari bo'yicha."""
    done = settled[settled["result"].notna()]
    rows = []
    for col, res in (("p_h", "H"), ("p_d", "D"), ("p_a", "A")):
        rows.append(pd.DataFrame({"p": done[col].astype(float), "hit": (done["result"] == res).astype(float)}))
    if not rows or not len(done):
        return pd.DataFrame()
    long = pd.concat(rows)
    long["bin"] = pd.cut(long["p"], list(bins), include_lowest=True)
    g = long.groupby("bin", observed=True).agg(n=("p", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    return g[g["n"] > 0]
