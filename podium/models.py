"""Bettors: turn probabilities into value bets.

The interface follows georgedouzas/sports-betting (MIT): `fit(X, y, O)`, `predict_proba(X)`, `bet(X, O)`, all
scikit-learn compatible. The shape differs. A match has a fixed set of outcomes, so that library uses one column
per outcome; an award has a different field every year, so here each row is one candidate and `X["contest"]`
says which rows compete. Probabilities always sum to one within a contest.
"""

from __future__ import annotations

from abc import ABCMeta, abstractmethod

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from .fees import all_in

FLOOR = 1e-3


def normalize(values: np.ndarray, contests: pd.Series) -> np.ndarray:
    """Return values scaled to sum to one within each contest."""
    series = pd.Series(np.asarray(values, float), index=contests.index)
    totals = series.groupby(contests.to_numpy()).transform("sum")
    return (series / totals).to_numpy()


def kelly_fraction(probability: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Return the full-Kelly share of bankroll for a contract that costs `cost` and pays 1."""
    return np.clip((probability - cost) / (1 - cost), 0, None)


class BaseBettor(BaseEstimator, metaclass=ABCMeta):
    """Bet on the best candidate of a contest when the model's probability beats the all-in cost.

    Args:
        min_edge: Smallest expected profit per $1 contract worth acting on.
        kelly: Fraction of full Kelly to stake.
        max_stake: Largest share of bankroll on one contest.
    """

    def __init__(self, min_edge: float = 0.03, kelly: float = 0.25, max_stake: float = 0.02) -> None:
        self.min_edge = min_edge
        self.kelly = kelly
        self.max_stake = max_stake

    def fit(self, X: pd.DataFrame, y: pd.Series, O: pd.DataFrame | None = None) -> BaseBettor:  # noqa: E741
        """Fit on settled contests."""
        won = pd.Series(np.asarray(y), index=X.index).groupby(X["contest"]).sum()
        if not won.eq(1).all():
            raise ValueError(f"Contests without exactly one winner: {list(won[won.ne(1)].index[:5])}")
        self._fit(X, np.asarray(y, float))
        self.fitted_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return each candidate's probability of winning."""
        check_is_fitted(self, "fitted_")
        return normalize(self._scores(X), X["contest"])

    def bet(self, X: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:  # noqa: E741
        """Return the value bets. `O` has the columns `ask` and `fee_rate`, aligned with `X`."""
        table = X[["contest", "candidate"]].copy()
        table["probability"] = self.predict_proba(X)
        table["ask"] = O["ask"].to_numpy()
        table["cost"] = all_in(table["ask"], O["fee_rate"].to_numpy())
        table["edge"] = table["probability"] - table["cost"]
        table = table[(table["edge"] >= self.min_edge) & (table["cost"] < 1)]
        # One bet per contest: rivals' outcomes are not independent, so stacking them is not diversification.
        table = table.sort_values("edge", ascending=False).drop_duplicates("contest")
        fraction = self.kelly * kelly_fraction(table["probability"], table["cost"])
        return table.assign(stake=np.minimum(fraction, self.max_stake)).sort_index()

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None: ...

    @abstractmethod
    def _scores(self, X: pd.DataFrame) -> np.ndarray: ...


class MarketBettor(BaseBettor):
    """The market's own view: prices scaled to sum to one. The benchmark every other model has to beat."""

    def _fit(self, X, y) -> None:
        pass

    def _scores(self, X) -> np.ndarray:
        return X["price"].clip(lower=FLOOR).to_numpy()


class LogitBettor(BaseBettor):
    """Conditional logit over the field: each contest has one winner, chosen by a softmax of the features.

    With `features=("log_price",)` it learns one number, how far to sharpen (above 1) or flatten (below 1) the
    market. That is the favourite-longshot correction. Add the precursor awards to test whether they carry
    anything the price does not.
    """

    def __init__(self, features=("log_price",), l2=1.0, min_edge=0.03, kelly=0.25, max_stake=0.02) -> None:
        super().__init__(min_edge, kelly, max_stake)
        self.features = features
        self.l2 = l2

    def _matrix(self, X) -> np.ndarray:
        columns = []
        for name in self.features:
            columns.append(np.log(X["price"].clip(lower=FLOOR)) if name == "log_price" else X[name].astype(float))
        return np.column_stack(columns)

    def _fit(self, X, y) -> None:
        matrix = self._matrix(X)
        groups = pd.factorize(X["contest"])[0]
        # Shrink towards "the market is right" (price exponent 1) and "the feature adds nothing" (0).
        prior = np.array([1.0 if name == "log_price" else 0.0 for name in self.features])

        def loss(weights):
            scores = matrix @ weights
            top = np.full(groups.max() + 1, -np.inf)
            np.maximum.at(top, groups, scores)
            exp = np.exp(scores - top[groups])
            totals = np.bincount(groups, exp)
            probability = exp / totals[groups]
            value = -(y @ (scores - top[groups])) + np.log(totals).sum()
            gap = weights - prior
            return value + self.l2 * gap @ gap / 2, matrix.T @ (probability - y) + self.l2 * gap

        self.coef_ = minimize(loss, prior, jac=True, method="L-BFGS-B").x

    def _scores(self, X) -> np.ndarray:
        scores = pd.Series(self._matrix(X) @ self.coef_, index=X.index)
        return np.exp(scores - scores.groupby(X["contest"].to_numpy()).transform("max")).to_numpy()


class ClassifierBettor(BaseBettor):
    """Wrap any scikit-learn classifier, as sports-betting's bettor of the same name does."""

    def __init__(self, classifier=None, features=("price",), min_edge=0.03, kelly=0.25, max_stake=0.02) -> None:
        super().__init__(min_edge, kelly, max_stake)
        self.classifier = classifier
        self.features = features

    def _fit(self, X, y) -> None:
        self.classifier_ = clone(self.classifier).fit(X[list(self.features)], y.astype(int))

    def _scores(self, X) -> np.ndarray:
        return self.classifier_.predict_proba(X[list(self.features)])[:, 1].clip(FLOOR)
