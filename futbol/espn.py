"""ESPN'ning ochiq API'si: so'nggi natijalar (zarbalar bilan) va jonli hisob.

    https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/scoreboard?dates=YYYYMM

Jamoa nomlari ESPN va football-data.co.uk da har xil ("Real Sociedad" / "Sociedad").
Ularni moslash uchun ikkala manbada ham bor o'yinlar (sana + hisob) solishtiriladi, shuning
uchun har bir liga uchun qo'lda ro'yxat yozish shart emas.
"""

from __future__ import annotations

import gzip
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"

SLUGS = {
    "E0": "eng.1", "E1": "eng.2", "E2": "eng.3", "E3": "eng.4", "EC": "eng.5",
    "SP1": "esp.1", "SP2": "esp.2", "I1": "ita.1", "I2": "ita.2",
    "D1": "ger.1", "D2": "ger.2", "F1": "fra.1", "F2": "fra.2",
    "N1": "ned.1", "P1": "por.1", "B1": "bel.1", "T1": "tur.1", "G1": "gre.1",
    "SC0": "sco.1", "USA": "usa.1", "BRA": "bra.1", "ARG": "arg.1", "MEX": "mex.1",
}

# Moslash uchun umumiy o'yinlar topilmasa ishlatiladigan qo'lda yozilgan nomlar.
ALIASES = {
    "Athletic Club": "Ath Bilbao", "Atlético Madrid": "Ath Madrid", "Celta Vigo": "Celta",
    "Deportivo": "La Coruna", "Espanyol": "Espanol", "Racing Santander": "Santander",
    "Rayo Vallecano": "Vallecano", "Real Betis": "Betis", "Real Sociedad": "Sociedad",
    "Manchester United": "Man United", "Manchester City": "Man City",
    "Nottingham Forest": "Nottm Forest", "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham", "Brighton & Hove Albion": "Brighton",
    "Bayern Munich": "Bayern Munich", "Borussia Dortmund": "Dortmund",
    "Bayer Leverkusen": "Leverkusen", "Borussia Mönchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt", "Paris Saint-Germain": "Paris SG",
    "Internazionale": "Inter", "AC Milan": "Milan",
}


def key(name: str) -> str:
    """Nomni solishtirish uchun: kichik harf, urg'usiz, faqat harf va raqam."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def fetch(slug: str, dates: str | None = None) -> dict:
    url = BASE.format(slug=slug) + (f"?dates={dates}&limit=500" if dates else "")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
        if body[:2] == b"\x1f\x8b":
            body = gzip.decompress(body)
    return json.loads(body)


def parse(payload: dict) -> pd.DataFrame:
    """ESPN javobini jadvalga aylantiradi (barcha holatdagi o'yinlar)."""
    rows = []
    for e in payload.get("events", []):
        comp = e["competitions"][0]
        side = {c["homeAway"]: c for c in comp["competitors"]}
        if set(side) != {"home", "away"}:
            continue
        st = e["status"]

        def stat(team, name):
            for s in team.get("statistics", []):
                if s.get("name") == name:
                    try:
                        return float(s.get("displayValue"))
                    except (TypeError, ValueError):
                        return np.nan
            return np.nan

        h, a = side["home"], side["away"]
        rows.append(
            {
                "event_id": e.get("id"),
                "kickoff": pd.Timestamp(e["date"]),
                "date": pd.Timestamp(e["date"]).tz_localize(None).normalize(),
                "home": h["team"]["displayName"],
                "away": a["team"]["displayName"],
                "hg": pd.to_numeric(h.get("score"), errors="coerce"),
                "ag": pd.to_numeric(a.get("score"), errors="coerce"),
                "hs": stat(h, "totalShots"),
                "as_": stat(a, "totalShots"),
                "hst": stat(h, "shotsOnTarget"),
                "ast": stat(a, "shotsOnTarget"),
                "state": st["type"]["state"],  # pre / in / post
                "completed": bool(st["type"].get("completed")),
                "detail": st["type"].get("shortDetail") or st["type"].get("description"),
                "clock": float(st.get("clock") or 0.0),
                "period": int(st.get("period") or 0),
                "neutral": bool(comp.get("neutralSite", False)),
            }
        )
    return pd.DataFrame(rows)


def results(league: str, since, until=None) -> pd.DataFrame:
    """since sanasidan beri tugagan liga o'yinlari (oyma-oy so'raladi)."""
    slug = SLUGS[league]
    since = pd.Timestamp(since)
    until = pd.Timestamp(until) if until is not None else pd.Timestamp.today()
    frames = [parse(fetch(slug, m.strftime("%Y%m"))) for m in pd.period_range(since, until, freq="M")]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else parse({})
    if df.empty:
        return df
    df = df[df["completed"] & (df["date"] >= since)].drop_duplicates("event_id")
    return df.sort_values("kickoff").reset_index(drop=True)


def scoreboard(league: str, date=None) -> pd.DataFrame:
    """Bugungi (yoki berilgan kundagi) o'yinlar: jonli, tugagan va boshlanmaganlar."""
    dates = pd.Timestamp(date).strftime("%Y%m%d") if date is not None else None
    return parse(fetch(SLUGS[league], dates))


def match_minute(row) -> float:
    """ESPN soati (soniyalarda) -> o'yin daqiqasi."""
    if row["state"] == "pre":
        return 0.0
    if row["state"] == "post":
        return 95.0
    if "half" in str(row["detail"]).lower() and row["period"] <= 1 and row["clock"] >= 2700:
        return 45.0  # tanaffus
    return float(min(row["clock"] / 60.0, 95.0))


def name_map(espn: pd.DataFrame, db: pd.DataFrame) -> dict[str, str]:
    """ESPN nomi -> baza nomi. Avval umumiy o'yinlar bo'yicha, keyin qo'lda ro'yxat va nom o'xshashligi."""
    mapping: dict[str, str] = {}
    if len(espn) and len(db):
        a = espn[["date", "home", "away", "hg", "ag"]].astype({"hg": int, "ag": int})
        b = db[["date", "home", "away", "hg", "ag"]]
        pairs = []
        for shift in (0, -1, 1):  # vaqt mintaqasi tufayli sana bir kunga farq qilishi mumkin
            m = a.merge(b.assign(date=b["date"] + pd.Timedelta(days=shift)), on=["date", "hg", "ag"], suffixes=("_e", "_d"))
            pairs += list(zip(m["home_e"], m["home_d"])) + list(zip(m["away_e"], m["away_d"]))
        counts = pd.Series(pairs, dtype=object).value_counts()
        for (e_name, d_name), n in counts.items():
            # Bir kunda bir xil hisobli o'yinlar tasodifiy juftlik beradi; 2+ marta takrorlangani ishonchli.
            if n >= 2 and e_name not in mapping and d_name not in mapping.values():
                mapping[e_name] = d_name
    db_names = set(db["home"]) | set(db["away"])
    by_key = {key(n): n for n in db_names}
    for name in set(espn["home"]) | set(espn["away"]):
        if name in mapping:
            continue
        if name in ALIASES and ALIASES[name] in db_names:
            mapping[name] = ALIASES[name]
        elif key(name) in by_key:
            mapping[name] = by_key[key(name)]
    return mapping


def to_football_data(df: pd.DataFrame, league: str, mapping: dict[str, str]) -> pd.DataFrame:
    """Tugagan o'yinlarni football-data.co.uk formatiga o'tkazadi (data/fresh ga yozish uchun)."""
    return pd.DataFrame(
        {
            "Div": league,
            "Date": df["date"].dt.strftime("%d/%m/%Y"),
            "HomeTeam": df["home"].map(lambda t: mapping.get(t, t)),
            "AwayTeam": df["away"].map(lambda t: mapping.get(t, t)),
            "FTHG": df["hg"].astype(int),
            "FTAG": df["ag"].astype(int),
            "HS": df["hs"],
            "AS": df["as_"],
            "HST": df["hst"],
            "AST": df["ast"],
        }
    )


def update_league(league: str, db: pd.DataFrame, folder: Path) -> tuple[Path, pd.DataFrame, dict[str, str]]:
    """Liga uchun bazadagi oxirgi sanadan 30 kun oldindan boshlab ESPN natijalarini yuklaydi.

    30 kunlik ustma-ustlik nomlarni moslash uchun kerak; takroriy o'yinlar load_club da tashlanadi.
    """
    since = db["date"].max() - pd.Timedelta(days=30)
    espn = results(league, since)
    mapping = name_map(espn, db[db["date"] >= since - pd.Timedelta(days=7)])
    path = folder / f"{league}_espn.csv"
    folder.mkdir(parents=True, exist_ok=True)
    to_football_data(espn, league, mapping).to_csv(path, index=False)
    return path, espn, mapping
