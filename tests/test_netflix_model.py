import numpy as np
import pandas as pd
import pytest

from podium.netflix import NextWeek, features, outcomes, title_key, walk_forward


def charts(weeks=90, seed=0, stay=0.7):
    """The leader keeps #1 with chance `stay`; otherwise a new title takes it."""
    rng, rows, leader, age = np.random.default_rng(seed), [], "t0", 1
    for w in range(weeks):
        week = pd.Timestamp("2022-01-02") + pd.Timedelta(weeks=w)
        names = [leader] + [f"f{w}-{i}" for i in range(9)]
        rows += [{"week": week, "kind": "movie", "rank": i + 1, "title": n, "weeks": 1 if i else age, "hours": 10 - i}
                 for i, n in enumerate(names)]
        leader, age = (leader, age + 1) if rng.random() < stay else (f"t{w + 1}", 1)
    return pd.DataFrame(rows)


def test_titles_meet_across_spellings():
    assert title_key("Dr. Seuss’ The Grinch") == title_key("Dr. Seuss' the grinch")
    assert title_key("Émilie & Co.: Season 1") == "emilie and co"
    assert title_key("Stranger Things: Season 5") == title_key("Stranger Things 5") != title_key("Stranger Things 4")


def test_learns_how_often_the_leader_stays():
    table = features(charts(300))
    won = outcomes(table, 1)
    assert won[table["week"] == table["week"].max()].isna().all()
    known = won.notna()
    chance = NextWeek().fit(table[known], won[known]).predict(table)
    leads = known & (table["rank"] == 1)
    assert chance[leads].mean() == pytest.approx(won[leads].mean(), abs=0.02)
    assert chance[table["rank"] > 1].max() < 0.1


def test_predictions_never_use_later_charts():
    table = charts()
    changed = table.copy()
    late = changed["week"] > "2023-04-02"
    changed.loc[late, "title"] = changed.loc[late, "title"] + "x"
    first, second = (walk_forward(features(t), "movie", 1, "2023-02-01", "2023-04-02") for t in (table, changed))
    assert first["chance"].tolist() == second["chance"].tolist() and len(first)
