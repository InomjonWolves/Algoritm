"""Ma'lumotlarni yuklash.

Barcha manbalar bitta standart jadvalga keltiriladi:

    date | home | away | hg | ag | neutral | tournament

Ixtiyoriy ustunlar: odds_h, odds_d, odds_a (bukmeker koeffitsiyentlari, bozor o'rtachasi),
hs, as_ (zarbalar), hst, ast (darvozaga zarbalar).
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

# Klub o'yinlari (2000 - hozir, ~38 liga). Manba: football-data.co.uk va clubelo.com,
# bitta faylga yig'ilgan: https://github.com/xgabora/Club-Football-Match-Data-2000-2025
CLUB_URL = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
CLUB_PATH = DATA_DIR / "club_matches.csv"

LEAGUES = {
    "E0": "Angliya - Premier liga",
    "E1": "Angliya - Championship",
    "E2": "Angliya - League One",
    "E3": "Angliya - League Two",
    "EC": "Angliya - National League",
    "SP1": "Ispaniya - La Liga",
    "SP2": "Ispaniya - Segunda",
    "I1": "Italiya - Seriya A",
    "I2": "Italiya - Seriya B",
    "D1": "Germaniya - Bundesliga",
    "D2": "Germaniya - 2. Bundesliga",
    "F1": "Fransiya - Liga 1",
    "F2": "Fransiya - Liga 2",
    "N1": "Niderlandiya - Eredivisie",
    "P1": "Portugaliya - Primeira Liga",
    "B1": "Belgiya - Pro League",
    "T1": "Turkiya - Super Lig",
    "G1": "Gretsiya - Super Liga",
    "SC0": "Shotlandiya - Premyership",
    "SC1": "Shotlandiya - Championship",
    "SC2": "Shotlandiya - League One",
    "SC3": "Shotlandiya - League Two",
    "ARG": "Argentina", "AUT": "Avstriya", "BRA": "Braziliya", "CHN": "Xitoy",
    "DEN": "Daniya", "FIN": "Finlandiya", "IRL": "Irlandiya", "JAP": "Yaponiya",
    "MEX": "Meksika", "NOR": "Norvegiya", "POL": "Polsha", "ROM": "Ruminiya",
    "RUS": "Rossiya", "SUI": "Shveytsariya", "SWE": "Shvetsiya", "USA": "AQSh - MLS",
}
TOP5 = ["E0", "SP1", "I1", "D1", "F1"]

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


def download_club(path: Path = CLUB_PATH) -> Path:
    """Klub ligalari bazasini (~45 MB) yuklab oladi."""
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CLUB_URL, path)
    return path


def load_club(leagues: list[str] | None = None, path: Path = CLUB_PATH) -> pd.DataFrame:
    """Klub o'yinlari bazasini o'qiydi. leagues: masalan ["E0", "SP1"]; None - hammasi.

    "tournament" ustunida liga kodi turadi, shuning uchun har bir liga alohida modellanadi.
    """
    raw = pd.read_csv(path, low_memory=False)
    if leagues:
        unknown = set(leagues) - set(raw["Division"].unique())
        if unknown:
            raise ValueError(f"Noma'lum liga kodi: {', '.join(sorted(unknown))}")
        raw = raw[raw["Division"].isin(leagues)]
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHome", "FTAway"])
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["MatchDate"]),
            "home": raw["HomeTeam"].astype(str).str.strip(),
            "away": raw["AwayTeam"].astype(str).str.strip(),
            "hg": raw["FTHome"].astype(int),
            "ag": raw["FTAway"].astype(int),
            "neutral": False,
            "tournament": raw["Division"].astype(str),
            "odds_h": raw["OddHome"],
            "odds_d": raw["OddDraw"],
            "odds_a": raw["OddAway"],
            "hs": raw["HomeShots"],
            "as_": raw["AwayShots"],
            "hst": raw["HomeTarget"],
            "ast": raw["AwayTarget"],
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
        if {"HS", "AS", "HST", "AST"} <= set(raw.columns):
            df["hs"], df["as_"], df["hst"], df["ast"] = (raw[c].values for c in ("HS", "AS", "HST", "AST"))
        # Bukmeker koeffitsiyentlari: avval o'rtacha bozor, bo'lmasa Bet365.
        for prefix in ("Avg", "BbAv", "B365", "PS"):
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
