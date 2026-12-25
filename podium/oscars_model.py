"""Does knowing the precursor winners beat the Oscar market? Walk-forward, one year at a time."""

from __future__ import annotations

import pandas as pd

from .backtest import log_loss
from .models import LogitBettor, MarketBettor
from .precursors import FEATURES
from .resolver import pair


def precursor_walk_forward(nominees: pd.DataFrame, first_test_year: int = 2010) -> pd.DataFrame:
    """Return out-of-sample probabilities from precursor wins alone, one model per category."""
    pieces = []
    for _, rows in nominees.groupby("category"):
        for year in range(first_test_year, rows["film_year"].max() + 1):
            train, test = rows[rows["film_year"] < year], rows[rows["film_year"] == year]
            if len(test):
                model = LogitBettor(features=tuple(FEATURES)).fit(train, train["won"])
                pieces.append(test.assign(probability=model.predict_proba(test)))
    return pd.concat(pieces, ignore_index=True)


def accuracy(predicted: pd.DataFrame) -> pd.DataFrame:
    """Return, per category, how often the top pick won and the log loss per contest."""
    rows = []
    for category, group in predicted.groupby("category"):
        picks = group.loc[group.groupby("contest")["probability"].idxmax()]
        rows.append({
            "category": category, "contests": len(picks), "top_pick_won": picks["won"].mean(),
            "log_loss": log_loss(group["probability"].to_numpy(), group["won"].to_numpy()),
        })
    return pd.DataFrame(rows)


def versus_market(predicted: pd.DataFrame, history: pd.DataFrame, days_before: int = 1) -> pd.DataFrame:
    """Return the log loss of model and market on the contests both cover."""
    prices = history[(history["days_before"] == days_before) & history["price"].notna()]
    rows = []
    for contest, group in predicted.groupby("contest"):
        market = prices[prices["contest"] == contest]
        mapping, _ = pair(list(group["candidate"]), list(market["candidate"]))
        market = market.assign(candidate=market["candidate"].map(mapping)).dropna(subset=["candidate"])
        if len(market) != len(group):
            continue
        merged = group.merge(market[["candidate", "price"]], on="candidate")
        implied = MarketBettor().fit(merged, merged["won"]).predict_proba(merged)
        blend = (implied * merged["probability"]) ** 0.5
        won = merged["won"].to_numpy()
        rows.append({
            "contest": contest,
            "model_loss": log_loss(merged["probability"].to_numpy(), won),
            "market_loss": log_loss(implied, won),
            "blend_loss": log_loss((blend / blend.sum()).to_numpy(), won),
            "model_right": int(won[merged["probability"].to_numpy().argmax()]),
            "market_right": int(won[implied.argmax()]),
        })
    return pd.DataFrame(rows)
