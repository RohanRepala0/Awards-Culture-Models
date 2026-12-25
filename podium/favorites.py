"""The favorites test, fixed on 25 December 2026, before any of the shows it will be judged on.

In settled contests, candidates priced above 75c about a week before the show won 81 of 82. The cut-off was chosen
after seeing that, so it proves nothing on its own. This module freezes the rule so new shows can test it.
Changing a constant below starts a new test: give it a new STRATEGY name rather than mixing the results.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from .backtest import exact_p_value
from .contests import UPCOMING
from .fees import all_in
from .sources.polymarket import best_ask

STRATEGY = "favorites-7d-v1"
MIN_PRICE = 0.75
MAX_SPREAD = 0.10
MAX_COST = 0.97  # above this, fees and spread leave nothing to win
ENTRY_DAYS = 7  # the horizon of the evidence: 00:00 UTC six days before the show's date
WINDOW = timedelta(hours=36)


def entry_window(show_date) -> tuple[datetime, datetime]:
    """Return when bets on a show may be placed."""
    opens = datetime(show_date.year, show_date.month, show_date.day, tzinfo=UTC) - timedelta(days=ENTRY_DAYS - 1)
    return opens, opens + WINDOW


def open_shows(now: datetime | None = None) -> dict[str, str]:
    """Return each upcoming show with 'open', 'closed', or when its window opens."""
    now, status = now or datetime.now(UTC), {}
    for (show, _), day in UPCOMING.items():
        opens, closes = entry_window(day)
        status[show] = "closed" if now >= closes else "open" if now >= opens else f"opens {opens:%Y-%m-%d %H:%M} UTC"
    return status


def select(aligned: pd.DataFrame, read_ask=best_ask) -> pd.DataFrame:
    """Return one bet per contest: the favorite, at the cheapest venue where it qualifies.

    Polymarket listings carry no size, so its order book is read for anything that would be bought.
    """
    columns = ["contest", "candidate", "venue", "market_id", "ask", "cost", "probability", "ask_size"]
    table = aligned[aligned["bid"].notna() & aligned["ask"].notna()].copy()
    table["mid"] = (table["bid"] + table["ask"]) / 2
    table = table[(table["mid"] > MIN_PRICE) & (table["ask"] - table["bid"] <= MAX_SPREAD + 1e-9)]
    rows = []
    for _, row in table.iterrows():
        ask, size = row["ask"], row["ask_size"]
        if row["venue"] == "polymarket":
            ask, size = read_ask(row["market_id"])
        # The listing can lag the book, so the spread is checked again on the price actually on offer.
        if np.isnan(ask) or ask - row["bid"] > MAX_SPREAD + 1e-9:
            continue
        cost = all_in(ask, row["fee_rate"])
        if cost <= MAX_COST:
            rows.append({
                "contest": row["contest"], "candidate": row["key"], "venue": row["venue"],
                "market_id": row["market_id"], "ask": ask, "cost": cost, "probability": row["mid"], "ask_size": size,
            })
    bets = pd.DataFrame(rows, columns=columns).sort_values(["contest", "cost"])
    return bets.drop_duplicates("contest").reset_index(drop=True)


def report(ledger: pd.DataFrame) -> dict:
    """Score the settled bets, counting each bet once whatever its size."""
    done = ledger[(ledger["strategy"] == STRATEGY) & ledger["won"].notna()]
    if done.empty:
        return {"settled": 0}
    cost, won = done["cost"].astype(float), done["won"].astype(float)
    return {
        "settled": len(done), "won": int(won.sum()), "needed_to_break_even": round(float(cost.sum()), 1),
        "yield": round(float((won - cost).sum() / cost.sum()), 3),
        "p_vs_break_even": round(exact_p_value(cost.to_numpy(), int(won.sum())), 3),
    }
