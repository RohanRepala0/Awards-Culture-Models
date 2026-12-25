"""Build the settled-market dataset: what each candidate traded at before the show, and who won."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pandas as pd

from .contests import CEREMONIES, is_placeholder
from .sources.polymarket import list_awards, price_before, price_history, settled_winner

HORIZONS = (1, 7, 30)
MAX_SETTLE_LAG_DAYS = 7


def decision_time(show: str, year: int, days_before: int) -> datetime | None:
    """Return the moment a bet is placed: 00:00 UTC on the show's date for one day out, and so on back.

    US shows start around 00:00 UTC the following day, so 'one day' is about 24 hours before the opening and
    never after an envelope is opened.
    """
    day = CEREMONIES.get((show, year))
    if day is None:
        return None
    return datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=days_before - 1)


def _date_agrees(show: str, year: int, event: dict) -> bool:
    """Return whether the market closed on or shortly after the date we believe the show was held."""
    closed = pd.to_datetime(event.get("closedTime"), utc=True, errors="coerce")
    if pd.isna(closed):
        return False
    lag = closed - pd.Timestamp(CEREMONIES[(show, year)], tz="UTC")
    return pd.Timedelta(0) <= lag <= pd.Timedelta(days=MAX_SETTLE_LAG_DAYS)


def build(workers: int = 8, sum_range: tuple[float, float] = (0.8, 1.3)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the dataset and a log of the contests left out, with the reason."""
    skipped, jobs = [], []
    for contest, event in sorted(list_awards(None, closed=True).items()):
        show, _, year = contest.split("/")
        if (show, int(year)) not in CEREMONIES:
            skipped.append((contest, "no fixed ceremony date"))
        elif not _date_agrees(show, int(year), event):
            skipped.append((contest, "settlement date does not match the ceremony"))
        else:
            results = [settled_winner(m) for m in event["markets"]]
            if sum(r is True for r in results) != 1:
                skipped.append((contest, "not exactly one winner"))
            else:
                jobs += [
                    (contest, m, r)
                    for m, r in zip(event["markets"], results, strict=True)
                    if r or not is_placeholder((m.get("groupItemTitle") or "x").strip())
                ]

    with ThreadPoolExecutor(workers) as pool:
        histories = list(pool.map(lambda job: price_history(job[1]), jobs))

    rows = []
    for (contest, market, won), points in zip(jobs, histories, strict=True):
        show, _, year = contest.split("/")
        name = (market.get("groupItemTitle") or "").strip() or market["question"]
        for days in HORIZONS:
            quote = price_before(points, decision_time(show, int(year), days))
            if quote is not None or won:
                rows.append({
                    "date": CEREMONIES[(show, int(year))],
                    "contest": contest,
                    "show": show,
                    "candidate": name,
                    "days_before": days,
                    "price": quote,
                    "fee_rate": 0.05 if show in ("nfl", "nfl-draft", "nba-draft", "heisman") else 0.01,
                    "placeholder": is_placeholder(name),
                    "won": int(bool(won)),
                })
    frame = pd.DataFrame(rows)
    # A contest is usable at a horizon only if its eventual winner was priced by then and the prices roughly sum
    # to one. The first condition looks at the result, but it removes contests, never individual losing bets.
    keep = []
    for (contest, days), group in frame.groupby(["contest", "days_before"]):
        total = group["price"].sum()
        if group.loc[group["won"].eq(1), "price"].isna().any() or len(group) < 2:
            skipped.append((contest, f"winner not priced {days}d out"))
        elif not sum_range[0] <= total <= sum_range[1]:
            skipped.append((contest, f"prices sum to {total:.2f} at {days}d"))
        else:
            keep.append(group)
    data = pd.concat(keep).sort_values(["date", "contest", "days_before", "candidate"])
    return data.reset_index(drop=True), pd.DataFrame(skipped, columns=["contest", "reason"])
