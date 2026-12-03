"""Buyruq qatori.

    python -m futbol download                       # terma jamoalar + klub ligalari bazalari
    python -m futbol update                         # top-5 liganing joriy mavsumi (har hafta)
    python -m futbol update E1 N1 P1                # boshqa ligalar
    python -m futbol leagues                        # mavjud ligalar ro'yxati

    python -m futbol live                           # top-5 ligada bugungi o'yinlar, jonli hisob bilan
    python -m futbol live --league SP1 --watch 60   # har 60 soniyada yangilash
    python -m futbol live Sociedad "Real Madrid" --score 0-1 --minute 30   # hisobni qo'lda kiritish
    python -m futbol live Sociedad "Real Madrid" --score 0-0 --minute 45 --xg 0.09-0.38 --red 0-0

    python -m futbol predict Uzbekistan Iran
    python -m futbol predict Spain Brazil --neutral
    python -m futbol predict Arsenal Chelsea        # liga avtomatik topiladi
    python -m futbol predict Arsenal Chelsea --save # bashoratni jurnalga yozish
    python -m futbol track                          # jurnaldagi bashoratlarni natijalar bilan solishtirish
    python -m futbol ratings --league E0
    python -m futbol ratings --top 20 --team Uzbekistan

    python -m futbol backtest --start 2022-01-01                  # terma jamoalar
    python -m futbol backtest --league top5 --start 2023-07-01    # klub ligalari, bukmeker bilan

O'zingiz yuklab olgan football-data.co.uk CSV fayllari bilan:
    python -m futbol backtest --files data/E0_2324.csv data/E0_2425.csv --start 2024-08-01
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import time

from . import apifootball, data, espn, live, tracker
from .backtest import MODEL_NAMES, backtest_leagues, dc_for, default_schedule, elo_for, is_international, report, value_bets
from .elo import OrderedLogit
from .metrics import encode

pd.set_option("display.width", 120)
pd.set_option("display.float_format", "{:.4f}".format)


# ---------------------------------------------------------------- loading
def expand_leagues(codes: list[str]) -> list[str]:
    out = []
    for c in codes:
        out.extend(data.TOP5 if c.lower() == "top5" else [c.upper()])
    return out


def ensure(path, downloader, what: str):
    if not path.exists():
        print(f"{what} topilmadi, yuklab olinmoqda...", flush=True)
        downloader()


def load_club(leagues: list[str] | None) -> pd.DataFrame:
    ensure(data.CLUB_PATH, data.download_club, "Klub ligalari bazasi")
    try:
        return data.load_club(leagues)
    except ValueError as e:
        sys.exit(f"{e}. Ro'yxat: python -m futbol leagues")


def load_international() -> pd.DataFrame:
    ensure(data.INTERNATIONAL_PATH, data.download_international, "Terma jamoalar bazasi")
    return data.load_international()


def load(args) -> pd.DataFrame:
    if getattr(args, "files", None):
        return data.load_football_data(args.files)
    if getattr(args, "league", None):
        return load_club(expand_leagues(args.league))
    return load_international()


def teams_of(df: pd.DataFrame) -> set[str]:
    return set(df["home"]) | set(df["away"])


def suggest(team: str, teams: set[str]) -> str:
    key = team.lower()[:4]
    close = sorted(t for t in teams if key in t.lower())[:10]
    return ", ".join(close) or "-"


def find_match_data(args) -> pd.DataFrame:
    """predict uchun: ikkala jamoa o'ynaydigan musobaqa ma'lumotini topadi."""
    if args.files or args.league:
        df = load(args)
        if not is_international(df) and df["tournament"].nunique() > 1:
            df = league_of(df, args.home, args.away)
            if df is None:
                sys.exit("Ikkala jamoa so'nggi bir yilda bitta ligada o'ynamagan.")
        return df

    intl = load_international()
    if {args.home, args.away} <= teams_of(intl):
        return intl
    club = load_club(None)
    df = league_of(club, args.home, args.away)
    if df is not None:
        return df
    for team in (args.home, args.away):
        if team not in teams_of(intl) | teams_of(club):
            sys.exit(f"'{team}' jamoasi topilmadi. O'xshashlari: {suggest(team, teams_of(intl) | teams_of(club))}")
    sys.exit("Bu ikki jamoa so'nggi bir yilda bitta ligada o'ynamagan. --league bilan ligani ko'rsating.")


def league_of(df: pd.DataFrame, home: str, away: str) -> pd.DataFrame | None:
    """Ikkala jamoa so'nggi bir yilda o'ynagan liga (bir nechta bo'lsa - eng yangisi)."""
    best, best_date = None, None
    for league, part in df.groupby("tournament"):
        recent = part[part["date"] >= part["date"].max() - pd.Timedelta(days=365)]
        if {home, away} <= teams_of(recent) and (best_date is None or part["date"].max() > best_date):
            best, best_date = league, part["date"].max()
    return None if best is None else df[df["tournament"] == best].reset_index(drop=True)


def fit_models(df: pd.DataFrame):
    """Elo (butun tarix bo'yicha) va Dixon-Coles (so'nggi yillar bo'yicha) ni o'qitadi."""
    _, years = default_schedule(df)
    elo = elo_for(df)
    diffs = elo.run(df)
    recent = (df["date"] >= df["date"].max() - pd.Timedelta(days=int(365.25 * years))).to_numpy()
    calib = OrderedLogit().fit(diffs[recent], encode(df["result"])[recent])
    dc = dc_for(df).fit(df[recent], ref_date=df["date"].max())
    return elo, calib, dc


def league_title(df: pd.DataFrame) -> str:
    if is_international(df):
        return "Terma jamoalar"
    code = df["tournament"].iloc[0]
    return f"{data.LEAGUES.get(code, code)} ({code})"


# --------------------------------------------------------------- commands
def cmd_download(args):
    if args.what in ("all", "international"):
        path = data.download_international()
        df = data.load_international(path)
        print(f"Terma jamoalar: {len(df)} ta o'yin ({df.date.min().date()} - {df.date.max().date()}) -> {path}")
    if args.what in ("all", "club"):
        path = data.download_club()
        df = data.load_club(None, path, fresh_dir=None)
        print(f"Klub ligalari: {len(df)} ta o'yin, {df.tournament.nunique()} ta liga "
              f"({df.date.min().date()} - {df.date.max().date()}) -> {path}")
        print("\nJoriy mavsum natijalari (top-5 liga):")
        cmd_update(argparse.Namespace(league=None))


def update_seasons(leagues: list[str]) -> None:
    season = data.current_season_code()
    for code in leagues:
        try:
            path = data.download_season(code, season)
        except ValueError as e:
            print(f"  {e}")
            continue
        except Exception as e:  # tarmoq xatosi: qolgan ligalarni davom ettiramiz
            print(f"  {code}: yuklab bo'lmadi ({e})")
            continue
        fresh = data.load_football_data([path])
        last = fresh["date"].max().date() if len(fresh) else "-"
        print(f"  {code} {data.LEAGUES.get(code, code)}: {len(fresh)} ta o'yin, oxirgisi {last}")


def cmd_update(args):
    leagues = expand_leagues(args.league) if args.league else data.TOP5
    print(f"Joriy mavsum ({data.current_season_code()}) natijalari yuklanmoqda...")
    print("football-data.co.uk (natijalar, zarbalar, koeffitsiyentlar):")
    update_seasons(leagues)
    print("ESPN (so'nggi natijalar va zarbalar):")
    for league in leagues:
        espn_update(league)


def cmd_leagues(args):
    df = load_club(None)
    g = df.groupby("tournament").agg(n=("home", "size"), start=("date", "min"), end=("date", "max"))
    print(f"{'kod':<6}{'liga':<34}{'o`yinlar':>9}   davr")
    for code in sorted(g.index, key=lambda c: (c not in data.TOP5, c)):
        r = g.loc[code]
        print(f"{code:<6}{data.LEAGUES.get(code, code):<34}{r.n:>9}   {r.start.year}-{r.end.year}")
    print("\n'top5' = " + " ".join(data.TOP5))


def cmd_backtest(args):
    df = load(args)
    print(f"Backtest: {args.start} dan ({league_title(df) if df['tournament'].nunique() == 1 or is_international(df) else 'ligalar: ' + ', '.join(sorted(df.tournament.unique()))})")
    out = backtest_leagues(df, args.start, args.end, refit_days=args.refit_days, train_years=args.train_years)
    if out.empty:
        sys.exit("Bu davrda o'yinlar yo'q.")
    print("\nBarcha o'yinlar:")
    print(report(out).to_string())

    if is_international(df):
        print("\nFaqat rasmiy o'yinlar (o'rtoqlik o'yinlarisiz):")
        print(report(out, out["tournament"] != "Friendly").to_string())
    elif out["tournament"].nunique() > 1:
        print("\nLigalar bo'yicha RPS (kichigi yaxshi):")
        rows = {}
        for code, part in out.groupby("tournament"):
            r = report(part)["rps"]
            rows[code] = {"liga": data.LEAGUES.get(code, code), "o'yinlar": len(part),
                          "ansambl": r[MODEL_NAMES["ens"]], "bukmeker": r.get(MODEL_NAMES["book"], np.nan)}
        print(pd.DataFrame(rows).T.to_string())

    vb = value_bets(out)
    if vb:
        print(f"\nPul tikish simulyatsiyasi (model bukmekerdan 5%+ yuqori baho bergan natijalarga 1 birlik):"
              f"\n  tikishlar: {vb['bets']}, yutgan: {vb['won']}, foyda: {vb['profit']:+.1f} birlik, ROI: {vb['roi']:+.1%}")
    print(
        "\naccuracy: kattasi yaxshi | log_loss, brier, rps: kichigi yaxshi"
        "\nModel bazaviydan sezilarli yaxshi bo'lishi kerak; bukmekerga yaqinlashish - yaxshi natija."
    )
    if args.save:
        out.to_csv(args.save, index=False)
        print(f"Batafsil bashoratlar: {args.save}")


def cmd_predict(args):
    df = find_match_data(args)
    for team in (args.home, args.away):
        if team not in teams_of(df):
            sys.exit(f"'{team}' jamoasi topilmadi. O'xshashlari: {suggest(team, teams_of(df))}")

    elo, calib, dc = fit_models(df)
    p_elo = calib.predict(elo.diff(args.home, args.away, args.neutral))[0]
    p_dc = dc.predict_one(args.home, args.away, args.neutral)
    p = 0.5 * p_elo + 0.5 * p_dc
    # Hisoblar jadvali ansambl G/D/M ehtimolliklariga moslanadi (jonli rejim bilan bir xil).
    lh, la = live.implied_rates(p, sum(dc.expected_goals(args.home, args.away, args.neutral)))
    _, m = live.hda(lh, la)

    where = "neytral maydon" if args.neutral else f"{args.home} uyida"
    print(f"\n{args.home} - {args.away}  ({where})")
    print(f"{league_title(df)}, ma'lumot {df['date'].max().date()} gacha")
    stale = (pd.Timestamp.today().normalize() - df["date"].max()).days
    intl = is_international(df)
    if stale > (45 if intl else 14):  # terma jamoalar o'yinlari kamdan-kam bo'ladi
        cmd = "python -m futbol download international" if intl else "python -m futbol update"
        print(f"Diqqat: ma'lumot {stale} kun eskirgan. Yangilash: {cmd}")
    print(f"Elo reyting: {elo.ratings[args.home]:.0f} vs {elo.ratings[args.away]:.0f}")
    print(f"Kutilayotgan gollar (xG): {lh:.2f} - {la:.2f}\n")
    print(f"{'':28}{'G`alaba':>10}{'Durang':>10}{'Mag`lub.':>10}")
    for name, q in [("Elo", p_elo), ("Dixon-Coles", p_dc), ("Ansambl (yakuniy)", p)]:
        print(f"{name:28}{q[0]:>10.1%}{q[1]:>10.1%}{q[2]:>10.1%}")
    labels = [f"{args.home} g'alabasi", "Durang", f"{args.away} g'alabasi"]
    print(f"\nBashorat: {labels[p.argmax()]} ({p.max():.1%})")

    flat = sorted(((m[i, j], i, j) for i in range(6) for j in range(6)), reverse=True)[:5]
    print("Eng ehtimolli hisoblar: " + ", ".join(f"{i}:{j} ({q:.1%})" for q, i, j in flat))
    over25 = sum(m[i, j] for i in range(m.shape[0]) for j in range(m.shape[1]) if i + j > 2)
    both = m[1:, 1:].sum()
    print(f"2.5 dan ko'p gol: {over25:.1%}   Ikkala jamoa gol uradi: {both:.1%}")
    print("Adolatli koeffitsiyentlar (1 X 2): " + "  ".join(f"{1 / q:.2f}" for q in p))

    if args.save:
        tracker.log_prediction(
            {
                "made_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
                "league": "INT" if is_international(df) else df["tournament"].iloc[0],
                "home": args.home, "away": args.away, "neutral": bool(args.neutral),
                "p_h": round(float(p[0]), 4), "p_d": round(float(p[1]), 4), "p_a": round(float(p[2]), 4),
                "xg_h": round(lh, 3), "xg_a": round(la, 3),
                "top_score": f"{flat[0][1]}:{flat[0][2]}",
                "data_until": df["date"].max().date().isoformat(),
            }
        )
        print(f"\nBashorat jurnalga yozildi ({tracker.PATH.name}). Natija chiqqach: python -m futbol track")


def cmd_track(args):
    preds = tracker.load()
    if preds.empty:
        sys.exit("Jurnal bo'sh. Avval bashorat qiling: python -m futbol predict Arsenal Chelsea --save")
    results = []
    for league, group in preds.groupby("league"):
        if league == "INT":
            res = load_international()
        else:
            if not args.no_update:
                espn_update(league)
            res = load_club([league])
        results.append(res.assign(tournament=league))
    settled = tracker.settle(preds, pd.concat(results, ignore_index=True))
    done = settled[settled["result"].notna()]
    print(f"Bashoratlar: {len(settled)} ta, natijasi chiqqani: {len(done)} ta\n")
    for r in settled.itertuples():
        probs = f"{r.p_h:5.1%} {r.p_d:5.1%} {r.p_a:5.1%}"
        if r.result is None or pd.isna(r.result):
            print(f"  {str(r.made_at)[:10]}  {r.home} - {r.away}  [{probs}]  eng ehtimolli {r.top_score}  ->  kutilmoqda")
        else:
            best = "HDA"[int(np.argmax([r.p_h, r.p_d, r.p_a]))]
            mark = "to'g'ri" if best == r.result else "xato"
            print(f"  {str(r.made_at)[:10]}  {r.home} - {r.away}  [{probs}]  eng ehtimolli {r.top_score}  ->  "
                  f"{int(r.hg)}:{int(r.ag)}  ({mark})")
    ev = tracker.evaluate(settled)
    if ev:
        print(f"\nG'olibni to'g'ri topish: {ev['accuracy']:.0%}   aniq hisob: {ev['exact_score']:.0%}   "
              f"log loss {ev['log_loss']:.3f}   RPS {ev['rps']:.3f}   (n={ev['n']})")
        print("Taqqoslash uchun, 7180 ta top-5 liga o'yinida: to'g'ri topish 53%, log loss 0.983, RPS 0.1995.")
        if ev["n"] < 30:
            print("Diqqat: o'yinlar soni kam, bu raqamlarga ishonib bo'lmaydi. Kamida 30-50 ta o'yin to'plang.")
        cal = tracker.calibration(settled)
        if len(cal) and ev["n"] >= 30:
            print("\nKalibrlash (model X% desa, haqiqatda necha foiz chiqdi):")
            print(cal.to_string(float_format=lambda v: f"{v:.2f}"))


def pct(q) -> str:
    return "  ".join(f"{x:6.1%}" for x in q)


def show_live(home: str, away: str, p_pre: np.ndarray, total: float, minute: float, gh: int, ga: int, state: str,
              xg: tuple | None = None, reds: tuple = (0, 0)) -> None:
    lh, la = live.implied_rates(p_pre, total)
    print(f"  {'':24}{'G`alaba':>8}{'Durang':>8}{'Mag`lub':>8}")
    print(f"  {'O`yin oldi bashorati':24}{pct(p_pre)}")
    if state == "pre":
        return
    notes = []
    if xg is not None and None not in xg and state == "in":
        lh, la = live.adjust_for_xg(lh, la, minute, *xg)
        notes.append(f"xG {xg[0]:.2f} - {xg[1]:.2f}")
    if any(reds) and state == "in":
        lh, la = live.adjust_for_red_cards(lh, la, *reds)
        notes.append(f"qizil kartochka {reds[0]} - {reds[1]}")
    if notes:
        print(f"  Hisobga olindi: {', '.join(notes)}")
    r = live.inplay(lh, la, minute, gh, ga)
    label = "Yakuniy natija" if state == "post" else f"Hozir ({minute:.0f}', {gh}:{ga})"
    print(f"  {label:24}{pct(r['probs'])}")
    if state == "post":
        return
    ng = r["next_goal"]
    print(f"  Keyingi gol: {home} {ng[0]:.0%} | gol bo'lmaydi {ng[1]:.0%} | {away} {ng[2]:.0%}")
    print(f"  Qolgan vaqtda kutilayotgan gollar: {r['remaining_xg'][0]:.2f} - {r['remaining_xg'][1]:.2f}")
    print("  Eng ehtimolli yakuniy hisoblar: " + ", ".join(f"{i}:{j} ({q:.0%})" for i, j, q in r["top_scores"]))


def resolve_team(name: str, df: pd.DataFrame) -> str:
    """Kichik-katta harf, apostrof va urg'ularga e'tibor bermay jamoa nomini topadi."""
    teams = teams_of(df)
    if name in teams:
        return name
    by_key = {espn.key(t): t for t in teams}
    return by_key.get(espn.key(name), espn.ALIASES.get(name, name))


def cmd_live(args):
    if args.home:
        return live_manual(args)
    leagues = expand_leagues(args.league) if args.league else data.TOP5
    models = {}
    seen_live = False
    use_api = not args.no_api and apifootball.available()
    print("API-Football: " + ("ulandi (haqiqiy xG va qizil kartochkalar hisobga olinadi)" if use_api
                              else "ishlatilmayapti, faqat ESPN (kalit: README'ga qarang)"))
    while True:
        print(f"\n=== {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC ===", flush=True)
        shown = live_now = 0
        if not args.no_api and not use_api and apifootball.available():
            use_api = True  # hisob keyinroq tiklangan bo'lishi mumkin
            print("API-Football ulandi (haqiqiy xG va qizil kartochkalar hisobga olinadi)")
        api_live = None  # shu aylanishda bir marta so'raladi, faqat jonli o'yin bo'lsa
        for league in leagues:
            if league not in espn.SLUGS:
                print(f"{league}: ESPN'da bu liga uchun manzil yo'q")
                continue
            try:
                board = espn.scoreboard(league)
            except Exception as e:
                print(f"{league}: ESPN'ga ulanib bo'lmadi ({e})")
                continue
            if board.empty:
                continue
            if league not in models:
                models[league] = refresh_and_fit(league)
            df, elo, calib, dc, mapping = models[league]
            print(f"\n{data.LEAGUES.get(league, league)} (model ma'lumoti {df['date'].max().date()} gacha)")
            if args.team:
                key = espn.key(args.team)
                board = board[[key in espn.key(h) or key in espn.key(a) for h, a in zip(board["home"], board["away"])]]
            for _, row in board.iterrows():
                live_now += row["state"] == "in"
                home = mapping.get(row["home"]) or resolve_team(row["home"], df)
                away = mapping.get(row["away"]) or resolve_team(row["away"], df)
                p_elo = calib.predict(elo.diff(home, away, row["neutral"]))[0]
                p_pre = 0.5 * p_elo + 0.5 * dc.predict_one(home, away, row["neutral"])
                total = sum(dc.expected_goals(home, away, row["neutral"]))
                gh = 0 if pd.isna(row["hg"]) else int(row["hg"])
                ga = 0 if pd.isna(row["ag"]) else int(row["ag"])
                status = {"pre": f"boshlanadi {row['kickoff']:%H:%M} UTC", "in": f"JONLI, {row['detail']}", "post": "tugadi"}[row["state"]]
                score = "-:-" if row["state"] == "pre" else f"{gh}:{ga}"
                print(f"\n{row['home']} {score} {row['away']}  ({status})")
                unknown = [t for t in (home, away) if t not in teams_of(df)]
                if unknown:
                    print(f"  ogohlantirish: {', '.join(unknown)} bazada yo'q, o'rtacha jamoa deb olindi")
                xg, reds = None, (0, 0)
                if use_api and row["state"] == "in":
                    if api_live is None:
                        api_live = api_call(lambda: apifootball.live_fixtures(leagues), pd.DataFrame())
                    xg, reds = api_details(api_live, league, row["home"], row["away"], budget=args.team is not None or live_now <= 3)
                show_live(row["home"], row["away"], p_pre, total, espn.match_minute(row), gh, ga, row["state"], xg, reds)
                shown += 1
        if not shown:
            print("Bugun tanlangan ligalarda (yoki shu jamoa uchun) o'yin yo'q.")
        if use_api and apifootball.last_remaining is not None:
            print(f"(API-Football: bugun qolgan so'rovlar {apifootball.last_remaining})")
        seen_live = seen_live or live_now > 0
        if not args.watch or not shown or (seen_live and not live_now):
            break  # kuzatuv rejimi: jonli o'yinlar tugagach to'xtaydi
        sys.stdout.flush()
        time.sleep(args.watch)


def api_call(fn, default):
    try:
        return fn()
    except Exception as e:
        print(f"  API-Football xatosi: {e}")
        return default


def api_details(api_live: pd.DataFrame, league: str, espn_home: str, espn_away: str, budget: bool):
    """API-Football'dan shu o'yinning xG va qizil kartochkalarini topadi."""
    if api_live is None or api_live.empty:
        return None, (0, 0)
    m = apifootball.find_fixture(api_live[api_live["league"] == league], espn_home, espn_away)
    if m is None:
        return None, (0, 0)
    reds = (int(m["red_h"]), int(m["red_a"]))
    if not budget:  # kunlik limitni tejash: ko'p jonli o'yin bo'lsa, xG faqat --team bilan so'raladi
        return None, reds
    return api_call(lambda: apifootball.fixture_xg(int(m["fixture_id"])), None), reds


def refresh_and_fit(league: str):
    """ESPN'dan so'nggi natijalarni yuklab, bazaga qo'shib, modellarni o'qitadi."""
    mapping = espn_update(league)
    df = load_club([league])
    elo, calib, dc = fit_models(df)
    return df, elo, calib, dc, mapping


def espn_update(league: str) -> dict[str, str]:
    """ESPN'dan liga natijalarini data/fresh ga yozadi. Qaytaradi: ESPN nomi -> baza nomi."""
    if league not in espn.SLUGS:
        return {}
    ensure(data.CLUB_PATH, data.download_club, "Klub ligalari bazasi")
    try:
        base = data.load_club([league], skip_espn=True)
        _, fresh, mapping = espn.update_league(league, base, data.FRESH_DIR)
    except Exception as e:
        print(f"  {league}: ESPN'dan yuklab bo'lmadi ({e})")
        return {}
    last = fresh["date"].max().date() if len(fresh) else "-"
    print(f"  {league} {data.LEAGUES.get(league, league)}: ESPN'dan {len(fresh)} ta o'yin, oxirgisi {last}", flush=True)
    return mapping


def live_manual(args):
    args.neutral = args.neutral or False
    df = find_match_data(args)
    home, away = resolve_team(args.home, df), resolve_team(args.away, df)
    for team in (home, away):
        if team not in teams_of(df):
            sys.exit(f"'{team}' jamoasi topilmadi. O'xshashlari: {suggest(team, teams_of(df))}")
    try:
        gh, ga = (int(x) for x in args.score.replace(":", "-").split("-"))
    except ValueError:
        sys.exit("Hisobni 1-0 yoki 1:0 ko'rinishida yozing.")
    elo, calib, dc = fit_models(df)
    p_pre = 0.5 * calib.predict(elo.diff(home, away, args.neutral))[0] + 0.5 * dc.predict_one(home, away, args.neutral)
    total = sum(dc.expected_goals(home, away, args.neutral))
    xg = None
    if args.xg:
        try:
            xg = tuple(float(x) for x in args.xg.replace(":", "-").split("-"))
        except ValueError:
            sys.exit("xG ni 0.4-1.1 ko'rinishida yozing.")
    reds = tuple(int(x) for x in args.red.replace(":", "-").split("-")) if args.red else (0, 0)
    print(f"\n{home} {gh}:{ga} {away}  ({args.minute:.0f}-daqiqa; model ma'lumoti {df['date'].max().date()} gacha)")
    show_live(home, away, p_pre, total, args.minute, gh, ga, "in", xg, reds)


def cmd_ratings(args):
    df = load(args)
    if not is_international(df) and df["tournament"].nunique() > 1:
        for _, part in df.groupby("tournament"):
            print_ratings(part.reset_index(drop=True), args)
            print()
    else:
        print_ratings(df, args)


def print_ratings(df: pd.DataFrame, args):
    elo, _, dc = fit_models(df)
    window, min_games = (730, 20) if is_international(df) else (180, 0)
    last_seen = pd.concat([df[["home", "date"]].set_axis(["team", "date"], axis=1),
                           df[["away", "date"]].set_axis(["team", "date"], axis=1)])
    active = set(last_seen[last_seen["date"] >= df["date"].max() - pd.Timedelta(days=window)]["team"])
    table = elo.table(min_games=min_games)
    table = table[table.index.isin(active)]
    strength = dc.ratings().set_index("team")

    print(f"{league_title(df)} - ma'lumot {df['date'].max().date()} gacha")
    print(f"{'':>4} {'jamoa':<28}{'Elo':>7}{'hujum':>8}{'himoya':>8}")
    for rank, (team, r) in enumerate(table.head(args.top).items(), 1):
        att = strength["attack"].get(team, np.nan)
        dfn = strength["defence"].get(team, np.nan)
        print(f"{rank:>3}. {team:<28}{r:7.0f}{att:+8.2f}{dfn:+8.2f}")
    print("hujum/himoya: o'rtacha jamoaga nisbatan (0 = o'rtacha, musbat = yaxshiroq)")
    if args.team:
        if args.team in table.index:
            pos = list(table.index).index(args.team) + 1
            print(f"\n{args.team}: {table[args.team]:.0f} (faol jamoalar orasida {pos}-o'rin)")
        else:
            print(f"\n{args.team}: faol jamoalar ro'yxatida topilmadi")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="futbol", description="Futbol natijalarini bashorat qilish")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_source(p):
        p.add_argument("--league", nargs="+", metavar="KOD", help="klub ligasi kodlari, masalan E0 SP1 yoki top5")
        p.add_argument("--files", nargs="+", metavar="CSV", help="football-data.co.uk CSV fayllari")

    p = sub.add_parser("download", help="ma'lumotlar bazasini yuklab olish")
    p.add_argument("what", nargs="?", choices=["all", "international", "club"], default="all")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("update", help="joriy mavsum natijalarini yuklash (standart: top-5 liga)")
    p.add_argument("league", nargs="*", metavar="KOD", help="liga kodlari, masalan E0 E1 yoki top5")
    p.set_defaults(func=cmd_update)

    sub.add_parser("leagues", help="mavjud klub ligalari ro'yxati").set_defaults(func=cmd_leagues)

    p = sub.add_parser("backtest", help="modelni o'tmish o'yinlarida sinash")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end")
    p.add_argument("--refit-days", type=int, help="necha kunda qayta o'qitish (standart: klub 7, terma 30)")
    p.add_argument("--train-years", type=float, help="o'qitish oynasi, yil (standart: klub 5, terma 8)")
    p.add_argument("--save", help="bashoratlarni CSV ga saqlash")
    add_source(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("predict", help="bitta o'yinni bashorat qilish")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--neutral", action="store_true", help="neytral maydon")
    p.add_argument("--save", action="store_true", help="bashoratni jurnalga yozish (keyin: track)")
    add_source(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("track", help="jurnaldagi bashoratlarni natijalar bilan solishtirish")
    p.add_argument("--no-update", action="store_true", help="ESPN'dan so'nggi natijalarni yuklamaslik")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("live", help="jonli o'yinlar: hisob va daqiqaga qarab ehtimolliklar")
    p.add_argument("home", nargs="?", help="qo'lda rejim: uy jamoasi")
    p.add_argument("away", nargs="?", help="qo'lda rejim: mehmon jamoa")
    p.add_argument("--score", default="0-0", help="qo'lda rejim: joriy hisob, masalan 1-0")
    p.add_argument("--minute", type=float, default=0.0, help="qo'lda rejim: o'yin daqiqasi")
    p.add_argument("--neutral", action="store_true")
    p.add_argument("--watch", type=int, metavar="SONIYA", help="har N soniyada yangilash; jonli o'yinlar tugagach to'xtaydi")
    p.add_argument("--team", help="faqat shu jamoa ishtirok etgan o'yin (nomning bir qismi)")
    p.add_argument("--xg", help="qo'lda rejim: shu paytgacha xG, masalan 0.4-1.1")
    p.add_argument("--red", help="qo'lda rejim: qizil kartochkalar, masalan 0-1")
    p.add_argument("--no-api", action="store_true", help="API-Football'ni ishlatmaslik")
    add_source(p)
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("ratings", help="reyting jadvali (Elo, hujum, himoya)")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--team")
    add_source(p)
    p.set_defaults(func=cmd_ratings)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
