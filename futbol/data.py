"""Ma'lumotlarni yuklash.

Barcha manbalar bitta standart jadvalga keltiriladi:

    date | home | away | hg | ag | neutral | tournament

Ixtiyoriy ustunlar: odds_h, odds_d, odds_a (bukmeker koeffitsiyentlari, bozor o'rtachasi),
hs, as_ (zarbalar), hst, ast (darvozaga zarbalar).
"""

from __future__ import annotations

import re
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

# Joriy mavsum: football-data.co.uk har hafta yangilanadi. Yuklangan fayllar shu papkaga
# tushadi va load_club ularni asosiy bazaga avtomatik qo'shadi.
FRESH_DIR = DATA_DIR / "fresh"
SEASON_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
SEASON_FILE_LEAGUES = [
    "E0", "E1", "E2", "E3", "EC", "SP1", "SP2", "I1", "I2", "D1", "D2", "F1", "F2",
    "N1", "P1", "B1", "T1", "G1", "SC0", "SC1", "SC2", "SC3",
]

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


def _fetch(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        path.write_bytes(resp.read())
    return path


def download_international(path: Path = INTERNATIONAL_PATH) -> Path:
    """Terma jamoalar o'yinlari bazasini (1872 - hozir) yuklab oladi."""
    return _fetch(INTERNATIONAL_URL, path)


def current_season_code(today=None) -> str:
    """Yevropa mavsumi kodi: 2026-yil dekabr -> "2627", 2027-yil mart -> "2627"."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def download_season(league: str, season: str | None = None, folder: Path = FRESH_DIR) -> Path:
    """football-data.co.uk dan bitta liganing joriy (yoki berilgan) mavsum faylini yuklaydi."""
    if league not in SEASON_FILE_LEAGUES:
        raise ValueError(f"{league}: joriy mavsum fayli faqat shu ligalar uchun bor: {' '.join(SEASON_FILE_LEAGUES)}")
    season = season or current_season_code()
    return _fetch(SEASON_URL.format(season=season, league=league), folder / f"{league}_{season}.csv")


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
    return _fetch(CLUB_URL, path)


def load_club(
    leagues: list[str] | None = None,
    path: Path = CLUB_PATH,
    fresh_dir: Path | None = FRESH_DIR,
    skip_espn: bool = False,
) -> pd.DataFrame:
    """Klub o'yinlari bazasini o'qiydi. leagues: masalan ["E0", "SP1"]; None - hammasi.

    "tournament" ustunida liga kodi turadi, shuning uchun har bir liga alohida modellanadi.
    fresh_dir dagi football-data.co.uk va ESPN fayllari (joriy mavsum) bazaga qo'shiladi.
    skip_espn=True: ESPN fayllarisiz (ESPN'dan qaysi sanadan boshlab yuklashni aniqlash uchun).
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
    fresh = sorted(fresh_dir.glob("*.csv")) if fresh_dir is not None and fresh_dir.exists() else []
    if leagues:
        fresh = [f for f in fresh if f.stem.split("_")[0] in leagues]
    if skip_espn:
        fresh = [f for f in fresh if not f.stem.endswith("_espn")]
    # football-data.co.uk fayllari (koeffitsiyentlari bor) ESPN fayllaridan oldin qo'shiladi.
    for f in sorted(fresh, key=lambda f: f.stem.endswith("_espn")):
        extra = load_football_data([f])
        if len(extra):
            df = add_new_matches(unify_names(df), unify_names(extra.drop(columns="result"), reference=df))
    return _finish(unify_names(df))


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def unify_names(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bir jamoaning har xil yozilishini birlashtiradi ("Nottm Forest" / "Nott'm Forest").

    reference berilsa, nomlar o'sha jadvaldagi yozilishga keltiriladi; aks holda eng ko'p
    uchraydigan yozilish tanlanadi.
    """
    src = df if reference is None else reference
    names = pd.concat([src["home"], src["away"]])
    best = {}
    for name, _ in names.value_counts().items():
        best.setdefault(_name_key(name), name)
    fix = lambda t: best.get(_name_key(t), t)
    return df.assign(home=df["home"].map(fix), away=df["away"].map(fix))


def add_new_matches(df: pd.DataFrame, extra: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """extra dagi o'yinlardan bazada yo'qlarini qo'shadi.

    Bir o'yin ikki manbada sanasi bir-ikki kunga farq qilishi mumkin (vaqt mintaqasi), shuning
    uchun bir xil uy/mehmon jufti +-days kun ichida bo'lsa - bu o'sha o'yin.
    """
    m = extra.reset_index().merge(df[["home", "away", "date"]], on=["home", "away"], how="left", suffixes=("", "_old"))
    dup = (m["date"] - m["date_old"]).abs() <= pd.Timedelta(days=days)
    seen = set(m.loc[dup, "index"])
    new = extra.loc[[i for i in extra.index if i not in seen]]
    return pd.concat([df, new], ignore_index=True) if len(new) else df


def load_football_data(paths: list[Path] | list[str]) -> pd.DataFrame:
    """football-data.co.uk formatidagi klub ligasi CSV fayllarini o'qiydi.

    Masalan: https://www.football-data.co.uk/mmz4281/2425/E0.csv (Angliya Premier ligasi).
    Bir nechta mavsum fayllarini birga berish mumkin.
    """
    frames = []
    for p in paths:
        raw = pd.read_csv(p, encoding="latin-1")
        raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        if raw.empty:
            continue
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
    if not frames:
        return _finish(pd.DataFrame(columns=STANDARD_COLUMNS).astype({"hg": int, "ag": int}))
    return _finish(pd.concat(frames, ignore_index=True))


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["result"] = np.select([df.hg > df.ag, df.hg == df.ag], ["H", "D"], "A")
    return df
