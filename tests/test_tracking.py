from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from podium import tracking
from podium.closing import closing_time
from podium.contests import UPCOMING, from_kalshi_show, from_polymarket
from podium.favorites import open_shows
from podium.paper import Ledger


def rows(contest, *quotes, venue="kalshi"):
    return [{"contest": contest, "key": k, "venue": venue, "market_id": f"{venue}-{k}", "bid": b, "ask": a,
             "fee_rate": 0.07, "ask_size": 50.0} for k, b, a in quotes]


def test_the_main_test_is_untouched():
    assert dict(UPCOMING) == {("critics-choice", 2027): date(2027, 1, 3), ("golden-globes", 2027): date(2027, 1, 10),
                              ("oscars", 2027): date(2027, 3, 14)}
    assert set(open_shows()) == {"critics-choice", "golden-globes", "oscars"}


def test_windows_open_one_show_at_a_time():
    assert tracking.windows(datetime(2027, 1, 4, 18, 20, tzinfo=UTC))["golden-globes"] == "open"
    for (show, _), day in tracking.TRACKED.items():
        opens, _ = tracking.entry_window(day)
        assert [s for s, state in tracking.windows(opens).items() if state == "open"] == [show]


def test_favorite_is_taken_at_any_price_from_the_cheapest_venue():
    table = pd.DataFrame(rows("grammys/x/2027", ("a", 0.30, 0.34), ("b", 0.20, 0.22))
                         + rows("grammys/x/2027", ("a", 0.30, 0.33), venue="novig")
                         + rows("emmys/x/2027", ("a", 0.5, 0.52)))
    picks, skipped = tracking.pick(table)
    assert picks[["candidate", "venue", "ask"]].values.tolist() == [["a", "novig", 0.33]] and skipped == []


@pytest.mark.parametrize("leader", [("a", 0.40, 0.70), ("a", np.nan, np.nan), ("a", 0.60, np.nan)])
def test_a_long_shot_never_stands_in_for_a_leader_without_a_price(leader):
    picks, skipped = tracking.pick(pd.DataFrame(rows("sag/x/2027", leader, ("b", 0.05, 0.07))))
    assert picks.empty and skipped == ["sag/x/2027"]


def test_report_scores_each_price_group_apart(tmp_path):
    ledger = Ledger(tmp_path / "t.csv")
    picks, _ = tracking.pick(pd.DataFrame(rows("sag/x/2027", ("a", 0.64, 0.66)) + rows("sag/y/2027", ("b", 0.8, 0.82))))
    assert len(tracking.place(ledger, picks)) == len(picks)
    ledger.settle("sag/x/2027", "a")
    out = tracking.report(ledger.read())
    assert out["settled"].tolist() == [0, 0, 1, 0] and out["open"].tolist() == [0, 0, 0, 1]
    assert out["cents_per_contract"].iloc[2] == pytest.approx(100 * (1 - 0.66 - 0.07 * 0.66 * 0.34), abs=0.06)


def test_afternoon_shows_get_an_earlier_final_price():
    assert closing_time("bafta/film/2027").hour == 15 and closing_time("grammys/x/2027").hour == 18
    assert closing_time("oscars/picture/2027").hour == 21


def test_grammy_and_actor_award_names():
    for title in ("Grammy Winner: Best Rap Album", "Grammy winner · Best Rap Album"):
        assert from_kalshi_show("KXGRAMMY-BRAPA69", title) == "grammys/rap-album/2027"
    assert from_polymarket("Grammys: Best Rap Album Winner", 2027) == "grammys/rap-album/2027"
    assert from_kalshi_show("KXSAGAWARD-CAST27", "Actor Award for Outstanding Performance by a Cast in a Motion Picture"
                            ).startswith("sag/")


def test_picks_settle_from_the_exchange_only_after_the_show(tmp_path):
    ledger = Ledger(tmp_path / "t.csv")
    picks, _ = tracking.pick(pd.DataFrame(rows("sag/x/2027", ("a", 0.6, 0.62)) + rows("sag/y/2027", ("b", 0.8, 0.82))
                                          + rows("sag/z/2027", ("c", 0.5, 0.52))))
    assert len(tracking.place(ledger, picks)) == len(picks)
    results = {"kalshi-a": True, "kalshi-b": False, "kalshi-c": None}
    assert tracking.settle(ledger, datetime(2027, 2, 28, 12, tzinfo=UTC), lambda v, m: results[m]) == (0, [])
    assert tracking.settle(ledger, datetime(2027, 3, 1, 17, tzinfo=UTC), lambda v, m: results[m]) == (2, ["sag/z/2027"])
    assert ledger.read().set_index("candidate")["won"].reindex(["a", "b"]).tolist() == [1, 0]


def test_a_second_run_cannot_add_a_new_favorite(tmp_path):
    ledger = Ledger(tmp_path / "t.csv")
    for name in ("a", "b"):
        tracking.place(ledger, tracking.pick(pd.DataFrame(rows("sag/x/2027", (name, 0.6, 0.62))))[0])
    assert ledger.read()["candidate"].tolist() == ["a"]
