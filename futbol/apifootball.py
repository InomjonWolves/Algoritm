"""API-Football (api-football.com): jonli hisob, haqiqiy xG, kartochkalar, tarkiblar.

Kalit kerak (bepul tarif: kuniga 100 so'rov). Kompyuteringizda uni muhit o'zgaruvchisiga yozing:

    Windows (PowerShell):  $env:API_FOOTBALL_KEY="kalitingiz"
    Mac / Linux:           export API_FOOTBALL_KEY="kalitingiz"

So'rovlar soni cheklangani uchun bu modul faqat kerakli narsani so'raydi:
* barcha jonli o'yinlar (hisob, daqiqa, kartochkalar) - 1 so'rov;
* tanlangan o'yinning statistikasi (xG) - har bir o'yin uchun 1 so'rov.

Bepul tarif joriy mavsum taqvimi va natijalarini bermaydi (faqat 2022-2024), lekin jonli
o'yinlar va ularning statistikasi ishlaydi. So'nggi natijalar ESPN'dan olinadi.
"""

from __future__ import annotations

import gzip
import json
import os
import urllib.request

import pandas as pd

BASE = "https://v3.football.api-sports.io"
KEY_ENV = "API_FOOTBALL_KEY"

LEAGUE_IDS = {
    "E0": 39, "E1": 40, "SP1": 140, "SP2": 141, "I1": 135, "I2": 136, "D1": 78, "D2": 79,
    "F1": 61, "F2": 62, "N1": 88, "P1": 94, "B1": 144, "T1": 203, "SC0": 179, "G1": 197,
}

last_remaining: str | None = None  # kunlik qolgan so'rovlar (javob sarlavhasidan)


class ApiError(RuntimeError):
    pass


def get(path: str, **params) -> list | dict:
    global last_remaining
    query = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{BASE}/{path}" + (f"?{query}" if query else "")
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"}
    if os.environ.get(KEY_ENV):
        headers["x-apisports-key"] = os.environ[KEY_ENV]
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        last_remaining = resp.headers.get("x-ratelimit-requests-remaining") or last_remaining
        body = resp.read()
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    payload = json.loads(body)
    if payload.get("errors"):
        raise ApiError(str(payload["errors"]))
    return payload.get("response", [])


def available() -> bool:
    """Kalit bormi va API javob beryaptimi (1 so'rov sarflamaydi: /status hisoblanmaydi)."""
    try:
        status = get("status")
    except Exception:
        return False
    return bool(isinstance(status, dict) and (status.get("subscription") or {}).get("active"))


def parse_live(fixtures: list) -> pd.DataFrame:
    rows = []
    for f in fixtures:
        events = f.get("events") or []

        def reds(team_id):
            return sum(1 for e in events if e.get("type") == "Card" and "Red" in str(e.get("detail"))
                       and (e.get("team") or {}).get("id") == team_id)

        st = f["fixture"]["status"]
        rows.append(
            {
                "fixture_id": f["fixture"]["id"],
                "league_id": f["league"]["id"],
                "season": f["league"].get("season"),
                "home": f["teams"]["home"]["name"],
                "away": f["teams"]["away"]["name"],
                "hg": f["goals"]["home"] or 0,
                "ag": f["goals"]["away"] or 0,
                "status": st.get("short"),
                "minute": float(st.get("elapsed") or 0) + float(st.get("extra") or 0),
                "red_h": reds(f["teams"]["home"]["id"]),
                "red_a": reds(f["teams"]["away"]["id"]),
            }
        )
    return pd.DataFrame(rows)


def live_fixtures(leagues: list[str]) -> pd.DataFrame:
    ids = {LEAGUE_IDS[c]: c for c in leagues if c in LEAGUE_IDS}
    df = parse_live(get("fixtures", live="all"))
    if df.empty:
        return df
    df = df[df["league_id"].isin(ids)].copy()
    df["league"] = df["league_id"].map(ids)
    return df.reset_index(drop=True)


def parse_xg(stats: list) -> tuple[float | None, float | None]:
    """fixtures/statistics javobidan (uy xG, mehmon xG). Berilmagan bo'lsa None."""
    out = []
    for team in stats[:2]:
        val = {s["type"]: s["value"] for s in team.get("statistics", [])}.get("expected_goals")
        try:
            out.append(float(val))
        except (TypeError, ValueError):
            out.append(None)
    return tuple(out) if len(out) == 2 else (None, None)


def fixture_xg(fixture_id: int) -> tuple[float | None, float | None]:
    return parse_xg(get("fixtures/statistics", fixture=fixture_id))


def find_fixture(live: pd.DataFrame, home: str, away: str, min_ratio: float = 0.6) -> pd.Series | None:
    """Boshqa manbadagi (ESPN) jamoa nomlariga eng o'xshash jonli o'yinni topadi.

    Bir ligada bir vaqtda bir nechtagina o'yin bo'ladi, shuning uchun nomlarning o'xshashligi yetarli.
    Bepul tarif liga taqvimini bermaydi, aks holda nomlarni umumiy o'yinlar bo'yicha moslash mumkin edi.
    """
    from difflib import SequenceMatcher

    from .espn import key

    if live is None or live.empty:
        return None
    sim = lambda a, b: SequenceMatcher(None, key(a), key(b)).ratio()
    scores = [(sim(h, home) + sim(a, away)) / 2 for h, a in zip(live["home"], live["away"])]
    best = int(max(range(len(scores)), key=scores.__getitem__))
    return live.iloc[best] if scores[best] >= min_ratio else None
