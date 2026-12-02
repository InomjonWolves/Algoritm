"""Buyruq qatori.

    python -m futbol download
    python -m futbol backtest --start 2022-01-01
    python -m futbol predict Uzbekistan Iran
    python -m futbol predict Spain Brazil --neutral
    python -m futbol ratings --top 20

Klub ligasi uchun (football-data.co.uk CSV fayllari):
    python -m futbol backtest --club data/E0_2223.csv data/E0_2324.csv data/E0_2425.csv --start 2024-08-01
    python -m futbol predict Arsenal Chelsea --club data/E0_*.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import data
from .backtest import backtest, dc_for, elo_for, report
from .elo import OrderedLogit
from .metrics import encode

pd.set_option("display.width", 120)
pd.set_option("display.float_format", "{:.4f}".format)


def load(args) -> pd.DataFrame:
    if args.club:
        return data.load_football_data(args.club)
    if not data.INTERNATIONAL_PATH.exists():
        print("Ma'lumot topilmadi, yuklab olinmoqda...")
        data.download_international()
    return data.load_international()


def cmd_download(args):
    path = data.download_international()
    df = data.load_international(path)
    print(f"{len(df)} ta o'yin saqlandi: {path}  ({df.date.min().date()} - {df.date.max().date()})")


def cmd_backtest(args):
    df = load(args)
    print(f"Backtest: {args.start} dan, har {args.refit_days} kunda qayta o'qitish")
    out = backtest(df, args.start, args.end, refit_days=args.refit_days, train_years=args.train_years)
    print("\nBarcha o'yinlar:")
    print(report(out).to_string())
    if not args.club:
        competitive = out["tournament"] != "Friendly"
        print("\nFaqat rasmiy o'yinlar (o'rtoqlik o'yinlarisiz):")
        print(report(out, competitive).to_string())
    print(
        "\naccuracy: kattasi yaxshi | log_loss, brier, rps: kichigi yaxshi"
        "\nModel bazaviydan sezilarli yaxshi bo'lishi kerak; bukmekerga yaqinlashish - yaxshi natija."
    )
    if args.save:
        out.to_csv(args.save, index=False)
        print(f"Batafsil bashoratlar: {args.save}")


def cmd_predict(args):
    df = load(args)
    teams = set(df["home"]) | set(df["away"])
    for team in (args.home, args.away):
        if team not in teams:
            close = sorted(t for t in teams if team.lower()[:4] in t.lower())[:10]
            sys.exit(f"'{team}' jamoasi topilmadi. O'xshashlari: {', '.join(close) or '-'}")

    elo = elo_for(df)
    diffs = elo.run(df)
    recent = (df["date"] >= df["date"].max() - pd.Timedelta(days=int(365.25 * 8))).to_numpy()
    calib = OrderedLogit().fit(diffs[recent], encode(df["result"])[recent])
    p_elo = calib.predict(elo.diff(args.home, args.away, args.neutral))[0]

    dc = dc_for(df).fit(df[recent], ref_date=df["date"].max())
    p_dc = dc.predict_one(args.home, args.away, args.neutral)
    p = 0.5 * p_elo + 0.5 * p_dc
    lh, la = dc.expected_goals(args.home, args.away, args.neutral)
    m = dc.score_matrix(args.home, args.away, args.neutral)

    where = "neytral maydon" if args.neutral else f"{args.home} uyida"
    print(f"\n{args.home} - {args.away}  ({where})")
    print(f"Elo reyting: {elo.ratings[args.home]:.0f} vs {elo.ratings[args.away]:.0f}")
    print(f"Kutilayotgan gollar (xG): {lh:.2f} - {la:.2f}\n")
    print(f"{'':28}{'G`alaba':>10}{'Durang':>10}{'Mag`lub.':>10}")
    for name, q in [("Elo", p_elo), ("Dixon-Coles", p_dc), ("Ansambl (yakuniy)", p)]:
        print(f"{name:28}{q[0]:>10.1%}{q[1]:>10.1%}{q[2]:>10.1%}")
    labels = [f"{args.home} g'alabasi", "Durang", f"{args.away} g'alabasi"]
    print(f"\nBashorat: {labels[p.argmax()]} ({p.max():.1%})")

    flat = sorted(((m[i, j], i, j) for i in range(6) for j in range(6)), reverse=True)[:5]
    print("Eng ehtimolli hisoblar: " + ", ".join(f"{i}:{j} ({q:.1%})" for q, i, j in flat))
    print("Adolatli koeffitsiyentlar: " + "  ".join(f"{1 / q:.2f}" for q in p))


def cmd_ratings(args):
    df = load(args)
    elo = elo_for(df)
    elo.run(df)
    last_seen = pd.concat([df[["home", "date"]].set_axis(["team", "date"], axis=1), df[["away", "date"]].set_axis(["team", "date"], axis=1)])
    active = set(last_seen[last_seen["date"] >= df["date"].max() - pd.Timedelta(days=730)]["team"])
    table = elo.table(min_games=20)
    table = table[table.index.isin(active)]
    for rank, (team, r) in enumerate(table.head(args.top).items(), 1):
        print(f"{rank:>3}. {team:<28}{r:7.0f}")
    if args.team:
        if args.team in table.index:
            pos = list(table.index).index(args.team) + 1
            print(f"\n{args.team}: {table[args.team]:.0f} (faol jamoalar orasida {pos}-o'rin)")
        else:
            print(f"\n{args.team}: faol jamoalar ro'yxatida topilmadi")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="futbol", description="Futbol natijalarini bashorat qilish")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_club(p):
        p.add_argument("--club", nargs="+", help="football-data.co.uk CSV fayllari (klub ligasi)")

    sub.add_parser("download", help="terma jamoalar bazasini yuklab olish").set_defaults(func=cmd_download)

    p = sub.add_parser("backtest", help="modelni o'tmish o'yinlarida sinash")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end")
    p.add_argument("--refit-days", type=int, default=30)
    p.add_argument("--train-years", type=float, default=8.0)
    p.add_argument("--save", help="bashoratlarni CSV ga saqlash")
    add_club(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("predict", help="bitta o'yinni bashorat qilish")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--neutral", action="store_true", help="neytral maydon")
    add_club(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("ratings", help="Elo reyting jadvali")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--team")
    add_club(p)
    p.set_defaults(func=cmd_ratings)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
