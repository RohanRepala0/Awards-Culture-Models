"""Compare live quotes across venues: fair values, value bets against the consensus, and hedged pairs."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .fees import all_in
from .resolver import pair


def align(quotes: pd.DataFrame) -> pd.DataFrame:
    """Add a `key` column that names each candidate the same way on every venue, per contest."""
    pieces = []
    for _, group in quotes.groupby("contest"):
        venues = group.groupby("venue").size().sort_values(ascending=False).index
        known: list[str] = []
        for venue in venues:
            rows = group[group["venue"] == venue]
            mapping, unpaired = pair(known, list(rows["candidate"]))
            known += unpaired
            pieces.append(rows.assign(key=[mapping.get(c, c) for c in rows["candidate"]]))
    return pd.concat(pieces, ignore_index=True) if pieces else quotes.assign(key=[])


def fair_values(aligned: pd.DataFrame, max_spread: float = 0.10) -> pd.DataFrame:
    """Add `fair`: the midpoint, scaled so a venue's field sums to at most one.

    Only a two-sided book with a tight spread gives a fair value. A field summing to less than one is left alone:
    the rest belongs to candidates with no usable quote.
    """
    out = aligned.copy()
    mid = (out["bid"].fillna(0.0) + out["ask"]) / 2
    # A missing bid below a cheap ask is a long shot nobody bids for, not an unknown price.
    usable = out["ask"].notna() & (out["ask"] - out["bid"].fillna(0.0) <= max_spread)
    out["mid"] = mid.where(usable)
    total = out.groupby(["venue", "contest"])["mid"].transform("sum")
    out["fair"] = out["mid"] / total.clip(lower=1.0)
    return out


def value_bets(aligned: pd.DataFrame, min_edge: float = 0.02) -> pd.DataFrame:
    """Return asks that are cheap against the average fair value of the *other* venues.

    The venue being bought from is left out of its own consensus. Including it, as a plain market average does,
    hides part of the very gap being looked for.
    """
    table = fair_values(aligned)
    rows = []
    for _, group in table.groupby(["contest", "key"]):
        for index, row in group.iterrows():
            others = group.loc[(group.index != index) & group["fair"].notna(), "fair"]
            if others.empty or np.isnan(row["ask"]):
                continue
            cost = all_in(row["ask"], row["fee_rate"])
            rows.append({
                "contest": row["contest"], "candidate": row["key"], "venue": row["venue"],
                "market_id": row["market_id"], "ask": row["ask"], "cost": cost, "probability": others.mean(),
                "edge": others.mean() - cost, "sources": len(others), "ask_size": row["ask_size"],
            })
    frame = pd.DataFrame(rows, columns=[
        "contest", "candidate", "venue", "market_id", "ask", "cost", "probability", "edge", "sources", "ask_size",
    ])
    return frame[frame["edge"] >= min_edge].sort_values("edge", ascending=False).reset_index(drop=True)


def hedged_pairs(aligned: pd.DataFrame, min_profit: float = 0.0) -> pd.DataFrame:
    """Return YES on one venue plus NO on another, for the same candidate, that cost less than $1 after fees.

    The pair pays exactly $1 only if both venues settle on the same facts. Compare the two `rules` texts first:
    ties, postponements and "award not given" clauses do differ.
    """
    rows = []
    for (contest, key), group in aligned.groupby(["contest", "key"]):
        for yes, no in itertools.permutations(group.to_dict("records"), 2):
            if yes["venue"] == no["venue"] or np.isnan(yes["ask"]) or np.isnan(no["bid"]):
                continue
            cost = all_in(yes["ask"], yes["fee_rate"]) + all_in(1 - no["bid"], no["fee_rate"])
            if 1 - cost > min_profit:
                rows.append({
                    "contest": contest, "candidate": key,
                    "buy_yes": yes["venue"], "yes_ask": yes["ask"], "yes_market": yes["market_id"],
                    "buy_no": no["venue"], "no_ask": round(1 - no["bid"], 4), "no_market": no["market_id"],
                    "cost": cost, "profit": 1 - cost,
                    "yes_rules": yes["rules"], "no_rules": no["rules"],
                })
    columns = ["contest", "candidate", "buy_yes", "yes_ask", "yes_market", "buy_no", "no_ask", "no_market",
               "cost", "profit", "yes_rules", "no_rules"]
    return pd.DataFrame(rows, columns=columns).sort_values("profit", ascending=False).reset_index(drop=True)
