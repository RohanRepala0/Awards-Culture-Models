from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from podium import check as module
from podium.check import FAILED, GO, PASSED, TOO_SMALL, Idea, IdeaError, check, choose, explain, read_idea, seal_date

BASE = Idea(name="t", why="w", data="culture", days=1, expect=15, max_price=0.9)


def market(edge=0.0, weeks=90, per_week=12, late_edge=None, seed=0):
    """One market per contest near 50c whose true chance is the price plus `edge`."""
    rng, rows = np.random.default_rng(seed), []
    for week in range(weeks):
        real = edge if late_edge is None or week < weeks * 2 // 3 else late_edge
        for i in range(per_week):
            mid = rng.uniform(0.4, 0.6)
            for days in (1, 3):
                rows.append({"date": pd.Timestamp("2024-01-03") + pd.Timedelta(weeks=week), "contest": f"{week}-{i}",
                             "show": "x", "candidate": "a", "days_before": days, "bid": mid - 0.01, "ask": mid + 0.01,
                             "fee_rate": 0.07, "won": 0})
            rows[-1]["won"] = rows[-2]["won"] = int(rng.random() < mid + real)
    return pd.DataFrame(rows)


def test_real_edge_passes_both_stages_and_opens_once(tmp_path):
    log, table = tmp_path / "log.csv", market(edge=0.25)
    assert check(BASE, table=table, log=log)["verdict"] == GO
    result = check(BASE, True, table, log)
    assert result["verdict"] == PASSED
    assert "paper test" in explain(result)
    with pytest.raises(IdeaError, match="already opened"):
        check(BASE, True, table, log)


def test_edge_that_vanishes_fails_on_the_sealed_dates(tmp_path):
    log, table = tmp_path / "log.csv", market(edge=0.25, late_edge=-0.2)
    assert check(BASE, table=table, log=log)["verdict"] == GO
    result = check(BASE, True, table, log)
    assert result["verdict"] == FAILED
    assert "sealed" in result["reasons"][0]


def test_loser_never_reaches_the_sealed_dates(tmp_path):
    log, table = tmp_path / "log.csv", market(edge=-0.1)
    with pytest.raises(IdeaError, match="without --open-sealed"):
        check(BASE, True, table, log)
    result = check(BASE, table=table, log=log)
    assert result["verdict"] == FAILED and "sealed" not in result
    with pytest.raises(IdeaError, match="stay closed"):
        check(BASE, True, table, log)


def test_fair_prices_almost_never_pass(tmp_path):
    passed = 0
    for seed in range(40):
        log, table = tmp_path / f"{seed}.csv", market(edge=0.03, per_week=6, seed=seed)  # about zero after costs
        if check(BASE, table=table, log=log)["verdict"] == GO:
            passed += check(BASE, True, table, log)["verdict"] == PASSED
    assert passed <= 2


def test_small_data_stops_before_any_result_and_is_not_counted(tmp_path):
    log = tmp_path / "log.csv"
    for idea, table in ((replace(BASE, expect=1), market()), (BASE, market(weeks=12))):
        result = check(idea, table=table, log=log)
        assert result["verdict"] == TOO_SMALL
        assert "early" not in result and not log.exists()


def test_first_stage_does_not_depend_on_sealed_results(tmp_path):
    table = market(edge=0.1)
    flipped = table.copy()
    late = flipped["date"] >= seal_date(table, "culture")
    flipped.loc[late, "won"] = 1 - flipped.loc[late, "won"]
    first, second = (check(BASE, table=t, log=tmp_path / f"{i}.csv") for i, t in enumerate((table, flipped)))
    assert explain(first) == explain(second)


def test_each_new_rule_raises_the_bar_but_a_new_name_does_not(tmp_path):
    log, table = tmp_path / "log.csv", market(edge=0.1)
    first = check(BASE, table=table, log=log)
    renamed = check(replace(BASE, name="other", why="other", expect=20), table=table, log=log)
    changed = check(replace(BASE, max_price=0.55), table=table, log=log)
    assert first["ideas"] == renamed["ideas"] == module.PRIOR["culture"] + 1
    assert changed["ideas"] == first["ideas"] + 1 and changed["confidence"] > first["confidence"]


def test_seal_counts_contests_not_weeks():
    busy = pd.concat([market(weeks=60, per_week=1), market(weeks=90, per_week=10).query("date >= '2025-02-26'")])
    early = busy[busy["date"] < seal_date(busy, "culture")]
    assert 0.6 < early["contest"].nunique() / busy["contest"].nunique() < 0.75


def quotes(*rows):
    names = ["contest", "candidate", "days_before", "bid", "ask", "won"]
    table = pd.DataFrame(rows, columns=names)
    return table.assign(date=pd.Timestamp("2025-01-01"), show="x", fee_rate=0.0)


def test_sides_costs_and_picks():
    table = quotes(("c", "a", 1, 0.80, 0.84, 1), ("c", "b", 1, 0.10, 0.12, 0), ("c", "wide", 1, 0.0, 1.0, 0))
    both = choose(replace(BASE, side="either", min_price=0.75, max_price=1.0), table)
    assert both[["candidate", "side"]].to_numpy().tolist() == [["a", "yes"], ["b", "no"]]
    assert both["cost"].tolist() == pytest.approx([0.84, 0.90])  # NO is bought at one minus the YES bid
    assert both["profit"].tolist() == pytest.approx([0.16, 0.10])
    favorite = choose(replace(BASE, side="either", pick="favorite", max_price=1.0), table)
    assert favorite["candidate"].tolist() == ["b"]
    assert choose(replace(BASE, pick="longshot"), table)["candidate"].tolist() == ["b"]


def test_moves_follow_the_side_bought_and_skip_empty_books():
    table = quotes(("c", "up", 1, 0.49, 0.51, 1), ("c", "up", 3, 0.29, 0.31, 1), ("c", "down", 1, 0.29, 0.31, 0),
                   ("c", "down", 3, 0.49, 0.51, 0), ("c", "new", 1, 0.79, 0.81, 0), ("c", "new", 3, 0.0, 1.0, 0))
    idea = replace(BASE, side="either", since_days=3, min_move=0.1)
    picked = choose(idea, table)
    assert sorted(zip(picked["candidate"], picked["side"], strict=True)) == [("down", "no"), ("up", "yes")]


@pytest.mark.parametrize("change", [
    {"data": "sports"}, {"days": 2}, {"side": "maybe"}, {"min_price": 75}, {"expect": 0}, {"why": " "},
    {"min_move": 0.1}, {"since_days": 1, "min_move": 0.1},
])
def test_bad_ideas_are_refused(change):
    with pytest.raises(IdeaError):
        replace(BASE, **change)


def test_idea_files(tmp_path):
    folder = module.DATA.parent / "ideas"
    assert all(read_idea(path) for path in folder.glob("*.toml"))
    for text, message in (("nmae = 'x'", "unknown setting"), ("name = 'x'", "missing"), ("name =", "cannot read")):
        (tmp_path / "bad.toml").write_text(text)
        with pytest.raises(IdeaError, match=message):
            read_idea(tmp_path / "bad.toml")
