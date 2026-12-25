"""Walk-forward backtest, one ceremony night at a time.

Every contest on a night is settled together and moves together (one film sweeps), so the night is the unit both
for splitting and for the confidence interval. Treating contests as independent would make the interval far too
narrow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

from .models import BaseBettor, MarketBettor


@dataclass
class Result:
    """What a backtest found."""

    bets: pd.DataFrame
    folds: pd.DataFrame
    summary: dict


def log_loss(probability: np.ndarray, won: np.ndarray) -> float:
    """Return the mean log loss per contest: minus the log of the winner's probability."""
    return float(-np.log(np.clip(probability[np.asarray(won) == 1], 1e-9, 1)).mean())


def cluster_interval(profit: np.ndarray, weight: np.ndarray, draws: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Return the 95% bootstrap interval of `sum(profit) / sum(weight)`, resampling whole nights."""
    if len(profit) < 2 or not weight.sum():
        return float("nan"), float("nan")
    index = np.random.default_rng(seed).integers(0, len(profit), (draws, len(profit)))
    totals = weight[index].sum(axis=1)
    ratio = profit[index].sum(axis=1)[totals > 0] / totals[totals > 0]
    return tuple(float(q) for q in np.quantile(ratio, [0.025, 0.975]))


def backtest(bettor: BaseBettor, data: pd.DataFrame, half_spread: float = 0.01, min_train_nights: int = 5) -> Result:
    """Fit on every earlier night, bet the next one, repeat.

    Args:
        bettor: An unfitted bettor.
        data: Rows of one horizon, with `date`, `contest`, `candidate`, `price`, `fee_rate` and `won`.
        half_spread: Added to the historical price to stand in for the ask, which the history does not record.
        min_train_nights: Nights held back for the first fit.
    """
    data = data.reset_index(drop=True)
    if data["price"].isna().any():
        raise ValueError("Every row needs a price.")
    nights = sorted(data["date"].unique())
    if len(nights) <= min_train_nights:
        raise ValueError(f"Need more than {min_train_nights} nights, got {len(nights)}.")
    folds, bets = [], []
    for night in nights[min_train_nights:]:
        train, test = data[data["date"] < night], data[data["date"] == night]
        model = clone(bettor).fit(train, train["won"])
        market = MarketBettor().fit(train, train["won"])
        ask = (test["price"] + half_spread).clip(upper=0.999)
        placed = model.bet(test, pd.DataFrame({"ask": ask, "fee_rate": test["fee_rate"]}))
        placed = placed.join(test[["date", "won"]])
        # One contract per bet, so the yield does not depend on the staking rule.
        placed["profit"] = placed["won"] - placed["cost"]
        bets.append(placed)
        contests = test["contest"].nunique()
        folds.append({
            "date": night, "shows": ",".join(sorted(test["contest"].str.split("/").str[0].unique())),
            "contests": contests, "bets": len(placed), "cost": placed["cost"].sum(),
            "profit": placed["profit"].sum(),
            "model_loss": log_loss(model.predict_proba(test), test["won"]) * contests,
            "market_loss": log_loss(market.predict_proba(test), test["won"]) * contests,
        })
    folds = pd.DataFrame(folds)
    count = folds["contests"].to_numpy(float)
    gain = (folds["market_loss"] - folds["model_loss"]).to_numpy()
    summary = {
        "nights": len(folds), "contests": int(count.sum()), "bets": int(folds["bets"].sum()),
        "yield": float(folds["profit"].sum() / folds["cost"].sum()) if folds["cost"].sum() else float("nan"),
        "yield_ci": cluster_interval(folds["profit"].to_numpy(), folds["cost"].to_numpy()),
        "market_log_loss": float(folds["market_loss"].sum() / count.sum()),
        "model_log_loss": float(folds["model_loss"].sum() / count.sum()),
        "log_loss_gain": float(gain.sum() / count.sum()),
        "log_loss_gain_ci": cluster_interval(gain, count),
    }
    return Result(pd.concat(bets, ignore_index=True), folds, summary)


def exact_p_value(prices: np.ndarray, wins: int) -> float:
    """Return the two-sided chance of a win count this far from the prices, if the prices were right.

    Exact (Poisson-binomial), so unlike the bootstrap it stays honest when a band has no losses at all. It treats
    candidates as independent, which flatters the evidence: one sweep decides several contests.
    """
    chances = np.array([1.0])
    for p in prices:
        chances = np.convolve(chances, [1 - p, p])
    return float(min(1.0, 2 * min(chances[: wins + 1].sum(), chances[wins:].sum())))


def calibration(data: pd.DataFrame, edges=(0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> pd.DataFrame:
    """Return, per price band, what candidates cost and how often they won."""
    rows = []
    bands = pd.cut(data["price"], list(edges))
    for band, group in data.groupby(bands, observed=True):
        nights = group.groupby("date").agg(n=("won", "size"), won=("won", "sum"), price=("price", "sum"))
        low, high = cluster_interval((nights["won"] - nights["price"]).to_numpy(float), nights["n"].to_numpy(float))
        rows.append({
            "price_band": str(band), "candidates": len(group), "mean_price": group["price"].mean(),
            "win_rate": group["won"].mean(), "gap": group["won"].mean() - group["price"].mean(),
            "gap_low": low, "gap_high": high,
            "p_exact": exact_p_value(group["price"].to_numpy(), int(group["won"].sum())),
        })
    return pd.DataFrame(rows)
