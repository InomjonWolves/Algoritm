import numpy as np
import pandas as pd
import pytest

from futbol import metrics
from futbol.backtest import backtest, report
from futbol.data import _finish, load_football_data
from futbol.elo import EloModel, OrderedLogit
from futbol.poisson import DixonColes


def synthetic_league(n_teams=10, seasons=4, seed=0, strengths=None):
    """Ma'lum kuchga ega jamoalar bilan soxta liga: model shu kuchlarni qayta topishi kerak."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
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
    df["tournament"] = "league"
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
