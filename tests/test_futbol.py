import numpy as np
import pandas as pd
import pytest

from futbol import metrics
from futbol.__main__ import league_of
from futbol.backtest import backtest, backtest_leagues, report, value_bets
from futbol.data import _finish, load_club, load_football_data
from futbol.elo import EloModel, OrderedLogit
from futbol.poisson import DixonColes


def synthetic_league(n_teams=10, seasons=4, seed=0, strengths=None, prefix="T", league="league"):
    """Ma'lum kuchga ega jamoalar bilan soxta liga: model shu kuchlarni qayta topishi kerak."""
    rng = np.random.default_rng(seed)
    teams = [f"{prefix}{i}" for i in range(n_teams)]
    if strengths is None:
        strengths = np.linspace(-0.5, 0.5, n_teams)
    rows = []
    day = pd.Timestamp("2015-08-01")
    for _ in range(seasons):
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                lh = np.exp(0.2 + 0.25 + strengths[h] - strengths[a])
                la = np.exp(0.2 + strengths[a] - strengths[h])
                rows.append((day, teams[h], teams[a], rng.poisson(lh), rng.poisson(la)))
                day += pd.Timedelta(days=1)
    df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    df["neutral"] = False
    df["tournament"] = league
    return _finish(df)


# ------------------------------------------------------------------ metrics
def test_metrics_perfect_and_uniform():
    y = np.array([0, 1, 2])
    perfect = np.eye(3)
    assert metrics.accuracy(perfect, y) == 1.0
    assert metrics.rps(perfect, y) == pytest.approx(0.0)
    assert metrics.brier(perfect, y) == pytest.approx(0.0)

    uniform = np.full((3, 3), 1 / 3)
    assert metrics.log_loss(uniform, y) == pytest.approx(np.log(3))
    assert metrics.brier(uniform, y) == pytest.approx(2 / 3)


def test_rps_rewards_near_misses():
    # Haqiqiy natija: uy g'alabasi. Durangga ishonish mehmon g'alabasiga ishonishdan yaxshiroq.
    y = np.array([0])
    assert metrics.rps(np.array([[0, 1, 0.0]]), y) < metrics.rps(np.array([[0, 0, 1.0]]), y)


def test_odds_to_probs_removes_margin():
    p = metrics.odds_to_probs(np.array([[2.0, 3.4, 3.8]]))
    assert p.sum() == pytest.approx(1.0)
    assert p[0, 0] > p[0, 1] > p[0, 2]


# --------------------------------------------------------------------- elo
def test_elo_update_is_zero_sum_and_rewards_winner():
    elo = EloModel()
    d = elo.update("A", "B", 3, 0, neutral=False, tournament="Friendly")
    assert d == pytest.approx(100.0)  # uy ustunligi
    assert elo.ratings["A"] > 1500 > elo.ratings["B"]
    assert elo.ratings["A"] + elo.ratings["B"] == pytest.approx(3000)


def test_elo_bigger_win_bigger_gain():
    small, big = EloModel(), EloModel()
    small.update("A", "B", 1, 0, True, "Friendly")
    big.update("A", "B", 4, 0, True, "Friendly")
    assert big.ratings["A"] > small.ratings["A"]


def test_ordered_logit_is_valid_and_monotonic():
    df = synthetic_league()
    diffs = EloModel(k_override=20).run(df)
    model = OrderedLogit().fit(diffs, metrics.encode(df["result"]))
    p = model.predict([-300, 0, 300])
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(np.diff(p[:, 0]) > 0)  # farq oshsa, uy g'alabasi ehtimoli oshadi
    assert np.all(np.diff(p[:, 2]) < 0)


# ------------------------------------------------------------ dixon-coles
def test_dixon_coles_recovers_strength_order():
    df = synthetic_league(n_teams=8, seasons=6)
    dc = DixonColes(xi=0.0).fit(df)
    r = dc.ratings().set_index("team")["strength"]
    assert r["T7"] > r["T0"]
    assert np.corrcoef(r.loc[[f"T{i}" for i in range(8)]], np.arange(8))[0, 1] > 0.9
    assert dc.home > 0


def test_dixon_coles_probabilities():
    df = synthetic_league()
    dc = DixonColes().fit(df)
    m = dc.score_matrix("T9", "T0")
    assert m.sum() == pytest.approx(1.0)
    p_strong_home = dc.predict_one("T9", "T0")
    p_weak_home = dc.predict_one("T0", "T9")
    assert p_strong_home.sum() == pytest.approx(1.0)
    assert p_strong_home[0] > p_weak_home[0]
    # Neytral maydonda uy jamoasining ustunligi kamayadi.
    assert dc.predict_one("T5", "T4", neutral=True)[0] < dc.predict_one("T5", "T4")[0]


def test_dixon_coles_unknown_team_is_average():
    dc = DixonColes().fit(synthetic_league())
    lh, la = dc.expected_goals("Yangi", "Boshqa", neutral=True)
    assert lh == pytest.approx(la)


# --------------------------------------------------------------- backtest
def test_backtest_has_no_future_leakage():
    """Kelajakdagi natijalarni o'zgartirish o'tmishdagi bashoratlarga ta'sir qilmasligi kerak."""
    df = synthetic_league(seasons=4)
    cut = pd.Timestamp("2016-04-01")
    tampered = df.copy()
    future = tampered["date"] >= cut
    tampered.loc[future, ["hg", "ag"]] = tampered.loc[future, ["ag", "hg"]].to_numpy()
    tampered = _finish(tampered.drop(columns="result"))

    assert future.sum() > 50

    kwargs = dict(start="2016-01-01", end=cut, refit_days=30, train_years=3, verbose=False)
    a = backtest(df, **kwargs)
    b = backtest(tampered, **kwargs)
    cols = [c for c in a.columns if c[-2:] in ("_H", "_D", "_A")]
    assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float))


def test_backtest_beats_baseline_on_synthetic_data():
    df = synthetic_league(n_teams=12, seasons=5, strengths=np.linspace(-0.7, 0.7, 12))
    out = backtest(df, start="2016-09-01", refit_days=60, train_years=3, verbose=False)
    assert len(out) > 200
    table = report(out)
    assert table.loc["Ansambl (Elo + Dixon-Coles)", "rps"] < table.loc["Bazaviy (faqat natijalar chastotasi)", "rps"]


# -------------------------------------------------------------------- data
def test_load_football_data_csv(tmp_path):
    csv = tmp_path / "E0.csv"
    csv.write_text(
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgH,AvgD,AvgA\n"
        "E0,16/08/2024,Man United,Fulham,1,0,H,1.60,4.20,5.50\n"
        "E0,17/08/2024,Ipswich,Liverpool,0,2,A,7.50,5.00,1.40\n"
        "E0,17/08/2024,Arsenal,Wolves,2,0,H,1.25,6.50,11.00\n"
    )
    df = load_football_data([csv])
    assert list(df["result"]) == ["H", "A", "H"]
    assert df["date"].iloc[0] == pd.Timestamp("2024-08-16")
    assert {"odds_h", "odds_d", "odds_a"} <= set(df.columns)
    assert not df["neutral"].any()


# ------------------------------------------------------------- club data
def test_dixon_coles_shot_blend_rewards_chance_creation():
    """Gollari bir xil, lekin ko'p zarba qiladigan jamoa zarbalar hisobga olinsa kuchliroq chiqadi."""
    df = synthetic_league(strengths=np.zeros(10), seasons=3)
    rng = np.random.default_rng(1)
    df["hst"] = rng.poisson(4, len(df)).astype(float)
    df["ast"] = rng.poisson(4, len(df)).astype(float)
    df.loc[df.home == "T0", "hst"] += 6
    df.loc[df.away == "T0", "ast"] += 6
    df["hs"] = df["hst"] + rng.poisson(6, len(df))
    df["as_"] = df["ast"] + rng.poisson(6, len(df))

    goals_only = DixonColes(xi=0.0).fit(df).ratings().set_index("team")["attack"]
    blended_model = DixonColes(xi=0.0, shot_weight=0.5).fit(df)
    blended = blended_model.ratings().set_index("team")["attack"]
    assert blended_model.shot_coef[0] > 0
    assert blended["T0"] > goals_only["T0"] + 0.1
    assert blended["T0"] == blended.max()


def test_report_compares_models_on_same_matches():
    out = pd.DataFrame({"result": ["H", "D", "A"]})
    for key in ("elo", "book"):
        out[[f"{key}_H", f"{key}_D", f"{key}_A"]] = [[0.5, 0.3, 0.2]] * 3
    out.loc[2, ["book_H", "book_D", "book_A"]] = np.nan
    table = report(out)
    assert set(table["n"]) == {2}


def test_value_bets_profit_and_roi():
    out = pd.DataFrame(
        {
            "result": ["H", "A", "D"],
            "odds_h": [2.5, 2.5, 1.5],
            "odds_d": [3.5, 3.5, 4.0],
            "odds_a": [3.0, 3.0, 6.0],
        }
    )
    # 1-o'yin: H ga tikiladi (0.5*2.5=1.25) va yutadi; 2-o'yin: H ga tikiladi va yutqazadi;
    # 3-o'yin: hech qaysi natija foydali emas.
    out[["ens_H", "ens_D", "ens_A"]] = [[0.5, 0.25, 0.25], [0.5, 0.25, 0.25], [0.6, 0.24, 0.16]]
    vb = value_bets(out, edge=0.05)
    assert vb == {"bets": 2, "won": 1, "profit": pytest.approx(0.5), "roi": pytest.approx(0.25)}


def test_backtest_leagues_models_each_league_separately():
    a = synthetic_league(prefix="A", league="L1")
    b = synthetic_league(prefix="B", league="L2", seed=5)
    both = pd.concat([a, b], ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    kwargs = dict(start="2016-01-01", refit_days=30, train_years=3, verbose=False)
    out = backtest_leagues(both, **kwargs)
    alone = backtest(a, **kwargs)
    got = out[out.tournament == "L1"]
    assert len(out) == len(alone) + len(backtest(b, **kwargs))
    assert np.allclose(got[["ens_H", "ens_D", "ens_A"]].to_numpy(), alone[["ens_H", "ens_D", "ens_A"]].to_numpy())


def test_league_of_finds_shared_league():
    a = synthetic_league(prefix="A", league="L1")
    b = synthetic_league(prefix="B", league="L2")
    both = pd.concat([a, b], ignore_index=True)
    assert set(league_of(both, "A1", "A2")["tournament"]) == {"L1"}
    assert league_of(both, "A1", "B2") is None


def test_load_club_csv(tmp_path):
    csv = tmp_path / "Matches.csv"
    csv.write_text(
        "Division,MatchDate,MatchTime,HomeTeam,AwayTeam,FTHome,FTAway,FTResult,"
        "HomeShots,AwayShots,HomeTarget,AwayTarget,OddHome,OddDraw,OddAway\n"
        "E0,2024-08-16,20:00:00,Man United,Fulham,1,0,H,14,10,5,2,1.6,4.2,5.5\n"
        "SP1,2024-08-17,,Getafe,Ath Bilbao,1,1,D,,,,,2.9,3.0,2.6\n"
        "E0,2024-08-17,,Ipswich,Liverpool,0,2,A,7,18,2,5,7.5,5.0,1.4\n"
        "E0,2024-08-18,,Arsenal,Wolves,,,,,,,,1.25,6.5,11.0\n"
    )
    df = load_club(["E0"], path=csv, fresh_dir=None)
    assert list(df["result"]) == ["H", "A"]  # natijasi yo'q o'yin tashlab yuboriladi
    assert set(df["tournament"]) == {"E0"}
    assert df["hst"].tolist() == [5, 2]
    assert len(load_club(None, path=csv, fresh_dir=None)) == 3
    with pytest.raises(ValueError):
        load_club(["XX"], path=csv, fresh_dir=None)


def test_load_club_merges_current_season_files(tmp_path):
    base = tmp_path / "Matches.csv"
    base.write_text(
        "Division,MatchDate,MatchTime,HomeTeam,AwayTeam,FTHome,FTAway,FTResult,"
        "HomeShots,AwayShots,HomeTarget,AwayTarget,OddHome,OddDraw,OddAway\n"
        "E0,2026-08-22,,Arsenal,Wolves,2,0,H,15,6,7,2,1.25,6.5,11.0\n"
        "SP1,2026-08-22,,Getafe,Sevilla,1,1,D,9,9,3,3,2.9,3.0,2.6\n"
    )
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "E0_2627.csv").write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,AvgH,AvgD,AvgA\n"
        "E0,22/08/2026,15:00,Arsenal,Wolves,2,0,H,15,6,7,2,1.25,6.5,11.0\n"  # bazada bor
        "E0,29/11/2026,15:00,Chelsea,Arsenal,1,3,A,10,14,3,8,2.6,3.4,2.7\n"  # yangi o'yin
    )
    (fresh / "SP1_2627.csv").write_text("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n")  # bo'sh
    df = load_club(["E0"], path=base, fresh_dir=fresh)
    assert len(df) == 2
    assert df["date"].max() == pd.Timestamp("2026-11-29")
    assert df.iloc[-1]["result"] == "A" and df.iloc[-1]["hst"] == 3
    assert len(load_club(None, path=base, fresh_dir=fresh)) == 3


def test_current_season_code():
    from futbol.data import current_season_code

    assert current_season_code("2026-12-02") == "2627"
    assert current_season_code("2027-03-15") == "2627"
    assert current_season_code("2027-07-01") == "2728"


# ------------------------------------------------------------- live / espn
def test_live_matches_prematch_at_kickoff_and_evolves():
    from futbol import live

    p = np.array([0.2, 0.25, 0.55])
    lh, la = live.implied_rates(p, total=2.8)
    assert live.inplay(lh, la, 0, 0, 0)["probs"] == pytest.approx(p, abs=1e-4)
    draws = [live.inplay(lh, la, m, 0, 0)["probs"][1] for m in (0, 30, 60, 85)]
    assert draws == sorted(draws)  # 0:0 da vaqt o'tgan sari durang ehtimoli oshadi
    assert live.inplay(lh, la, 95, 1, 0)["probs"][0] == pytest.approx(1.0)
    r = live.inplay(lh, la, 60, 0, 1)
    assert r["probs"][2] > p[2]  # mehmon gol urgan bo'lsa, uning g'alabasi ehtimoli oshadi
    assert r["next_goal"].sum() == pytest.approx(1.0)


def espn_event(eid, date, home, away, hg, ag, state="post", clock=5400, period=2, detail="FT"):
    team = lambda name, side, score, shots: {
        "homeAway": side,
        "team": {"displayName": name},
        "score": str(score),
        "statistics": [{"name": "totalShots", "displayValue": str(shots)}, {"name": "shotsOnTarget", "displayValue": "4"}],
    }
    return {
        "id": eid,
        "date": date,
        "status": {"clock": clock, "period": period, "type": {"state": state, "completed": state == "post", "shortDetail": detail}},
        "competitions": [{"competitors": [team(home, "home", hg, 12), team(away, "away", ag, 9)]}],
    }


def test_espn_parse_and_minute():
    from futbol import espn

    payload = {
        "events": [
            espn_event("1", "2026-12-02T18:00Z", "Real Sociedad", "Real Madrid", 0, 1, "in", 1830, 1, "31'"),
            espn_event("2", "2026-11-29T20:00Z", "Real Madrid", "Alavés", 1, 2),
        ]
    }
    df = espn.parse(payload)
    assert list(df["state"]) == ["in", "post"]
    assert df.loc[0, "date"] == pd.Timestamp("2026-12-02")
    assert df.loc[1, "hs"] == 12 and df.loc[1, "ast"] == 4
    assert espn.match_minute(df.loc[0]) == pytest.approx(30.5)
    assert espn.match_minute(df.loc[1]) == 95.0
    assert espn.key("Alavés") == "alaves"


def test_espn_name_map_uses_shared_matches():
    from futbol import espn

    db = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-08-16", "2026-08-23", "2026-08-30", "2026-08-30"]),
            "home": ["Sociedad", "Ath Bilbao", "Sociedad", "Alaves"],
            "away": ["Ath Bilbao", "Sociedad", "Alaves", "Ath Bilbao"],
            "hg": [2, 1, 3, 0],
            "ag": [0, 1, 1, 0],
        }
    )
    # ESPN sanalari UTC bo'yicha bir kun farq qilishi mumkin; nomlar umuman boshqacha.
    es = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-08-16", "2026-08-24", "2026-08-30", "2026-08-30"]),
            "home": ["Real Sociedad", "Athletic Club", "Real Sociedad", "Alavés"],
            "away": ["Athletic Club", "Real Sociedad", "Alavés", "Athletic Club"],
            "hg": [2, 1, 3, 0],
            "ag": [0, 1, 1, 0],
        }
    )
    m = espn.name_map(es, db)
    assert m == {"Real Sociedad": "Sociedad", "Athletic Club": "Ath Bilbao", "Alavés": "Alaves"}


def test_add_new_matches_tolerates_date_shift_and_unifies_names():
    from futbol.data import add_new_matches, unify_names

    base = pd.DataFrame(
        {"date": pd.to_datetime(["2026-08-16", "2026-08-23"]), "home": ["Nottm Forest", "Arsenal"],
         "away": ["Arsenal", "Nottm Forest"], "hg": [1, 2], "ag": [1, 0]}
    )
    extra = pd.DataFrame(
        {"date": pd.to_datetime(["2026-08-17", "2026-11-29"]), "home": ["Nott'm Forest", "Arsenal"],
         "away": ["Arsenal", "Nott'm Forest"], "hg": [1, 3], "ag": [1, 1]}
    )
    merged = add_new_matches(base, unify_names(extra, reference=base))
    assert len(merged) == 3  # 17-avgustdagi o'yin bazada 16-avgust sanasi bilan bor
    assert set(merged["home"]) | set(merged["away"]) == {"Nottm Forest", "Arsenal"}


# ---------------------------------------------------------- api-football
def test_live_xg_and_red_card_adjustments():
    from futbol import live

    lh, la = 1.0, 1.8
    # Kutilganidan kam imkoniyat yaratgan jamoaning tezligi pasayadi, lekin o'yin oldi baho ustun qoladi.
    h2, a2 = live.adjust_for_xg(lh, la, 45, 0.09, 0.38)
    assert h2 < lh and a2 < la and a2 > 0.8 * la
    assert live.adjust_for_xg(lh, la, 45, lh * 45 / 95, la * 45 / 95) == pytest.approx((lh, la))
    assert live.adjust_for_red_cards(lh, la, 0, 1) == pytest.approx((lh * 1.3, la * 0.7))
    assert live.adjust_for_red_cards(lh, la, 1, 1) == (lh, la)


def api_fixture(fid, home, away, gh, ag, elapsed, events=()):
    return {
        "fixture": {"id": fid, "status": {"short": "2H", "elapsed": elapsed, "extra": None}},
        "league": {"id": 140, "season": 2026},
        "teams": {"home": {"id": 1, "name": home}, "away": {"id": 2, "name": away}},
        "goals": {"home": gh, "away": ag},
        "events": list(events),
    }


def test_apifootball_parsing_and_matching():
    from futbol import apifootball

    red = {"type": "Card", "detail": "Red Card", "team": {"id": 2}}
    yellow = {"type": "Card", "detail": "Yellow Card", "team": {"id": 1}}
    live_df = apifootball.parse_live(
        [api_fixture(10, "Real Sociedad", "Real Madrid", 0, 1, 60, [red, yellow]),
         api_fixture(11, "Barcelona", "Atletico Madrid", 2, 2, 55)]
    )
    assert live_df.loc[0, ["red_h", "red_a"]].tolist() == [0, 1]
    assert live_df.loc[0, "minute"] == 60
    live_df["league"] = "SP1"
    assert apifootball.find_fixture(live_df, "Real Sociedad", "Real Madrid")["fixture_id"] == 10
    assert apifootball.find_fixture(live_df, "Barcelona", "Atlético Madrid")["fixture_id"] == 11
    assert apifootball.find_fixture(live_df, "Getafe", "Sevilla") is None

    stats = [{"statistics": [{"type": "expected_goals", "value": "0.09"}]},
             {"statistics": [{"type": "expected_goals", "value": "0.38"}]}]
    assert apifootball.parse_xg(stats) == (0.09, 0.38)
    assert apifootball.parse_xg([{"statistics": []}, {"statistics": []}]) == (None, None)


# ----------------------------------------------------------------- tracker
def test_tracker_log_settle_and_evaluate(tmp_path):
    from futbol import tracker

    path = tmp_path / "predictions.csv"
    base = {"league": "E0", "neutral": False, "xg_h": 1.8, "xg_a": 1.0, "data_until": "2026-12-01"}
    tracker.log_prediction({**base, "made_at": "2026-12-02 12:00", "home": "Chelsea", "away": "Crystal Palace",
                            "p_h": 0.56, "p_d": 0.23, "p_a": 0.21, "top_score": "1:1"}, path)
    tracker.log_prediction({**base, "made_at": "2026-12-02 15:00", "home": "Chelsea", "away": "Crystal Palace",
                            "p_h": 0.58, "p_d": 0.22, "p_a": 0.20, "top_score": "2:1"}, path)  # o'sha kun: yangilanadi
    tracker.log_prediction({**base, "made_at": "2026-12-02 15:00", "home": "Arsenal", "away": "Everton",
                            "p_h": 0.7, "p_d": 0.2, "p_a": 0.1, "top_score": "2:0"}, path)
    preds = tracker.load(path)
    assert len(preds) == 2 and preds.loc[preds.home == "Chelsea", "p_h"].iloc[0] == pytest.approx(0.58)

    results = pd.DataFrame({"date": pd.to_datetime(["2026-12-02", "2026-11-20"]),
                            "home": ["Chelsea", "Arsenal"], "away": ["Crystal Palace", "Everton"],
                            "hg": [2, 3], "ag": [1, 0]})
    settled = tracker.settle(preds, results)
    chelsea = settled[settled.home == "Chelsea"].iloc[0]
    assert (chelsea.hg, chelsea.ag, chelsea.result) == (2, 1, "H")
    assert pd.isna(settled[settled.home == "Arsenal"].iloc[0]["result"])  # o'yin bashoratdan oldin o'ynalgan: sanalmaydi
    ev = tracker.evaluate(settled)
    assert ev["n"] == 1 and ev["accuracy"] == 1.0 and ev["exact_score"] == 1.0
    assert ev["log_loss"] == pytest.approx(-np.log(0.58))
    assert tracker.evaluate(settled[settled.home == "Arsenal"]) == {}
