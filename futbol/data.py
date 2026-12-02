"""Ma'lumotlarni yuklash.

Barcha manbalar bitta standart jadvalga keltiriladi:

    date | home | away | hg | ag | neutral | tournament

Ixtiyoriy ustunlar: odds_h, odds_d, odds_a (bukmeker koeffitsiyentlari).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

INTERNATIONAL_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INTERNATIONAL_PATH = DATA_DIR / "international_results.csv"

STANDARD_COLUMNS = ["date", "home", "away", "hg", "ag", "neutral", "tournament"]


def download_international(path: Path = INTERNATIONAL_PATH) -> Path:
    """Terma jamoalar o'yinlari bazasini (1872 - hozir) yuklab oladi."""
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(INTERNATIONAL_URL, path)
    return path


def load_international(path: Path = INTERNATIONAL_PATH) -> pd.DataFrame:
    """martj42/international_results formatidagi CSV ni o'qiydi."""
    raw = pd.read_csv(path)
    raw = raw.dropna(subset=["home_score", "away_score"])
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["date"]),
            "home": raw["home_team"].astype(str),
            "away": raw["away_team"].astype(str),
            "hg": raw["home_score"].astype(int),
            "ag": raw["away_score"].astype(int),
            "neutral": raw["neutral"].astype(str).str.upper().eq("TRUE"),
            "tournament": raw["tournament"].astype(str),
        }
    )
    return _finish(df)


def load_football_data(paths: list[Path] | list[str]) -> pd.DataFrame:
    """football-data.co.uk formatidagi klub ligasi CSV fayllarini o'qiydi.

    Masalan: https://www.football-data.co.uk/mmz4281/2425/E0.csv (Angliya Premier ligasi).
    Bir nechta mavsum fayllarini birga berish mumkin.
    """
    frames = []
    for p in paths:
        raw = pd.read_csv(p, encoding="latin-1")
        raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
                "home": raw["HomeTeam"].astype(str),
                "away": raw["AwayTeam"].astype(str),
                "hg": raw["FTHG"].astype(int),
                "ag": raw["FTAG"].astype(int),
                "neutral": False,
                "tournament": str(raw["Div"].iloc[0]) if "Div" in raw else "league",
            }
        )
        # Bukmeker koeffitsiyentlari: avval o'rtacha bozor, bo'lmasa Bet365.
        for prefix in ("Avg", "B365", "PS"):
            cols = [f"{prefix}H", f"{prefix}D", f"{prefix}A"]
            if all(c in raw.columns for c in cols):
                df["odds_h"], df["odds_d"], df["odds_a"] = (raw[c].values for c in cols)
                break
        frames.append(df)
    return _finish(pd.concat(frames, ignore_index=True))


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["result"] = np.select([df.hg > df.ag, df.hg == df.ag], ["H", "D"], "A")
    return df
