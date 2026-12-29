"""Plant one fault at a time in clean data. Each must be found, and clean data must raise no alarm."""

import numpy as np
import pandas as pd
import pytest

from podium.audit import audit, read_number_ones, reconcile_billboard, reconcile_netflix, reconcile_oscars
from podium.check import Idea, IdeaError, check, choose, luck


def clean(contests=240, seed=0, leak=False):
    """Two candidates per contest, one winner, prices that are fair at both times."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(contests):
        early = rng.uniform(0.3, 0.7)
        late = float(np.clip(early + rng.normal(0, 0.05), 0.1, 0.9))
        first = int(rng.random() < late)
        if leak:  # the later price ignores what the earlier one already knew
            early = late - 0.1 * (2 * first - 1)
        for name, flip in (("a", False), ("b", True)):
            for days, price in ((1, late), (3, early)):
                mid = 1 - price if flip else price
                rows.append({"date": pd.Timestamp("2024-01-02") + pd.Timedelta(weeks=i // 4), "contest": f"c{i}",
                             "show": "netflix", "candidate": name, "days_before": days, "bid": mid - 0.01,
                             "ask": mid + 0.01, "fee_rate": 0.07, "won": 1 - first if flip else first})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", range(20))
def test_clean_data_raises_no_alarm(seed):
    assert audit(clean(seed=seed), "culture") == []


def repeat(t):
    return pd.concat([t, t.iloc[[5]]], ignore_index=True)


def copy(t):
    return pd.concat([t, t[t["contest"] == "c7"].assign(contest="other name")], ignore_index=True)


def cell(row, column, value):
    def change(t):
        t = t.astype({column: object}) if isinstance(value, str) else t
        t.loc[row, column] = value
        return t
    return change


def two_winners(t):
    t.loc[t["contest"] == "c3", "won"] = 1
    return t


@pytest.mark.parametrize(("plant", "words"), [
    (repeat, "listed twice"), (copy, "several names"), (two_winners, "more than one winner"),
    (cell(4, "bid", 0.99), "impossible prices"), (cell(4, "won", 2), "neither won nor lost"),
    (cell(4, "days_before", 0), "after the close"), (cell(4, "ask", np.nan), "missing values"),
    (cell(4, "date", pd.Timestamp("2025-01-01")), "more than one date"),
])
def test_each_planted_fault_is_found(plant, words):
    faults = audit(plant(clean()), "culture")
    assert any(words in f for f in faults), faults


def test_a_price_that_saw_the_result_is_found_but_sealed_rows_are_not_read():
    table = clean(leak=True)
    assert any("know too much" in f for f in audit(table, "culture"))
    assert audit(table, "culture", sealed_from=table["date"].min()) == []


def test_ladders_may_have_many_winners():
    assert audit(two_winners(clean()).assign(show="album-sales"), "culture") == []


def test_check_refuses_faulty_data(tmp_path):
    idea = Idea(name="t", why="w", data="culture", days=1, expect=15)
    with pytest.raises(IdeaError, match="listed twice"):
        check(idea, table=repeat(clean()), log=tmp_path / "log.csv")
    assert not (tmp_path / "log.csv").exists()


def test_luck_separates_a_real_signal_from_a_price_range():
    table = clean(600, leak=True)
    rule = Idea(name="t", why="w", data="culture", days=1, expect=5, side="either", since_days=3, min_move=0.05)
    risers = luck(rule, table, choose(rule, table))
    assert risers["as_good"] < 0.01
    plain = Idea(name="t", why="w", data="culture", days=1, expect=5)
    assert luck(plain, table, choose(plain, table)) is None


def test_winners_are_compared_with_another_source_and_unknown_is_not_a_match():
    history = pd.DataFrame({"show": "oscars", "contest": ["oscars/a", "oscars/b", "oscars/c"],
                            "candidate": ["Zoe Saldaña – “Emilia Pérez”", "Wrong Person", "Someone"], "won": 1})
    truth = pd.DataFrame({"contest": ["oscars/a", "oscars/b"], "candidate": ["Zoe Saldana", "Right Name"], "won": 1})
    found = reconcile_oscars(history, truth)["outcome"].tolist()
    assert found == ["match", "MISMATCH", "unknown: not in the other source"]


def test_worldwide_netflix_uses_the_english_chart():
    culture = pd.DataFrame({"series": "KXNETFLIXRANKMOVIEGLOBAL", "contest": "e", "won": [1, 0],
                            "candidate": ["English Film", "Other"], "date": pd.Timestamp("2026-04-07")})
    empty = pd.DataFrame(columns=["country_iso2", "weekly_rank", "category", "season_title", "show_title", "week"])
    world = pd.DataFrame({"week": "2026-04-05", "weekly_rank": 1,
                          "category": ["Films (English)", "Films (Non-English)"],
                          "show_title": ["English Film", "Bigger Film"], "season_title": np.nan})
    assert reconcile_netflix(culture, empty, world)["outcome"].tolist() == ["match"]


WIKI_TABLE = """{|
! Issue date
! Song
|-
| bgcolor=EDEAE0 | re
! scope=row | January 4
| "[[All I Want for Christmas Is You]]"
| [[Mariah Carey]]
| <ref>{{cite magazine|title=A 'title' "quoted"}}</ref>
|-
| bgcolor=EDEAE0 rowspan=2 | 1177
! scope=row | January 11
| rowspan=2 bgcolor=#FFFFBB| "[[Die with a Smile (song)|Die with a Smile]]" {{dagger}}
| rowspan=2 | [[Lady Gaga]]
|-
! scope="row"| {{dts|January 18}}
| <ref>{{cite magazine|title=x}}</ref>
|-
! scope="row"| {{dts|January 25}}
| style="background-color:#FFFFBB" | ''[[I'm the Problem (album)|I'm the Problem]]'' {{dagger}}
| [[Morgan Wallen]]
|}"""


def test_number_ones_are_read_with_cells_that_cover_several_weeks():
    found = read_number_ones(WIKI_TABLE, 2025)
    assert [found[pd.Timestamp(f"2025-01-{d}")] for d in ("04", "11", "18", "25")] == [
        "All I Want for Christmas Is You", "Die with a Smile", "Die with a Smile", "I'm the Problem"]


def test_a_wrong_billboard_winner_is_found_and_an_unlisted_one_is_not_a_match():
    table = pd.DataFrame([("KXTOPSONG", "a", "2025-01-06", "Die With A Smile by Lady Gaga", 1),
                          ("KXTOPSONG", "b", "2025-01-13", "Someone Else", 1), ("KXTOPSONG", "c", "2025-01-20", "X", 0),
                          ("KXTOPSONG", "d", "2025-06-02", "X", 1)],
                         columns=["series", "contest", "date", "candidate", "won"])
    table["date"] = pd.to_datetime(table["date"])
    out = reconcile_billboard(table, {"song": read_number_ones(WIKI_TABLE, 2025), "album": {}})
    assert out["outcome"].tolist() == [
        "match", "MISMATCH", "no listed candidate won", "unknown: not in the other source"]
