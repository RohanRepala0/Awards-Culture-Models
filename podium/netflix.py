"""Who tops Netflix's weekly US chart next week? A model of how titles already on the chart rise and fall.

It knows only the last published Top 10, so it cannot name new releases. It gives each current title a chance and puts
the rest on "something new".
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SOURCE = "https://www.netflix.com/tudum/top10/data/all-weeks-{}.tsv"
KINDS = {"Films": "movie", "TV": "show"}
FEATURES = ("top", "log_rank", "debut", "debut_rank", "age", "climb", "hours")
RIDGE = 1.0
MIN_WEEKS = 52


def title_key(name: str) -> str:
    """Return a title in a form where both sites' spellings meet: 'Untamed' and 'Untamed: Season 1' are one title."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", re.sub(r"['’`]", "", text)).strip()
    return re.sub(r" season (\d+)$", r" \1", re.sub(r" (season 1|limited series)$", "", text))


def build_chart(countries: pd.DataFrame, world: pd.DataFrame) -> pd.DataFrame:
    """Return the weekly US Top 10 with each title's worldwide hours that week, when it made the world lists."""
    us = countries[countries["country_iso2"] == "US"].copy()
    us["kind"] = us["category"].map(KINDS)
    world = world.assign(kind=np.where(world["category"].str.startswith("Films"), "movie", "show"))
    for table in (us, world):
        table["title"] = table["season_title"].fillna(table["show_title"])
    hours = world.groupby(["week", "kind", "title"])["weekly_hours_viewed"].max().rename("hours")
    us = us.join(hours, on=["week", "kind", "title"])
    us = us.rename(columns={"weekly_rank": "rank", "cumulative_weeks_in_top_10": "weeks"})
    return us[["week", "kind", "rank", "title", "weeks", "hours"]].sort_values(["week", "kind", "rank"])


def features(chart: pd.DataFrame) -> pd.DataFrame:
    """Describe each title on each chart, using that chart and the one before it."""
    table = chart.assign(week=pd.to_datetime(chart["week"])).reset_index(drop=True)
    before = table[["week", "kind", "title", "rank"]].assign(week=table["week"] + pd.Timedelta(days=7))
    table = table.merge(before.rename(columns={"rank": "was"}), on=["week", "kind", "title"], how="left")
    table["top"] = (table["rank"] == 1).astype(float)
    table["log_rank"] = -np.log(table["rank"])
    table["debut"] = (table["weeks"] == 1).astype(float)
    table["debut_rank"] = table["debut"] * table["log_rank"]
    table["age"] = np.log(table["weeks"])
    table["climb"] = np.log(table["was"].fillna(table["rank"]) / table["rank"])
    # Hours are worldwide and missing below the world lists, where half the smallest listed figure stands in.
    listed = table.groupby(["week", "kind"])["hours"]
    hours = table["hours"].fillna(listed.transform("min") / 2)
    table["hours"] = np.log(hours / hours.groupby([table["week"], table["kind"]]).transform("max")).fillna(0.0)
    return table


def outcomes(table: pd.DataFrame, place: int) -> pd.Series:
    """Return, per row, whether that title took `place` on the next chart. Missing when there is no next chart."""
    after = table.loc[table["rank"] == place, ["week", "kind", "title"]]
    after = after.assign(week=after["week"] - pd.Timedelta(days=7)).rename(columns={"title": "next"})
    joined = table[["week", "kind", "title"]].merge(after, on=["week", "kind"], how="left")
    return pd.Series(np.where(joined["next"].isna(), np.nan, joined["next"] == joined["title"]), index=table.index)


class NextWeek:
    """A conditional logit over the ten current titles and "something new"."""

    def fit(self, table: pd.DataFrame, won: pd.Series) -> NextWeek:
        X = table[list(FEATURES)].to_numpy(float)
        self.scale_ = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        X = X / self.scale_
        group = pd.factorize(table["week"])[0]
        y = won.to_numpy(float)
        new = 1 - np.bincount(group, y)

        def loss(beta):
            score = X @ beta[1:]
            odds = np.exp(score)
            total = np.exp(beta[0]) + np.bincount(group, odds)
            p = odds / total[group]
            value = -(y @ score + new.sum() * beta[0] - np.log(total).sum()) + RIDGE * beta[1:] @ beta[1:] / 2
            slope = np.concatenate([[(np.exp(beta[0]) / total).sum() - new.sum()], X.T @ (p - y) + RIDGE * beta[1:]])
            return value, slope

        self.beta_ = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Return each title's chance. What is missing from one is the chance of something new."""
        odds = np.exp(table[list(FEATURES)].to_numpy(float) / self.scale_ @ self.beta_[1:])
        group = pd.factorize(table["week"])[0]
        return odds / (np.exp(self.beta_[0]) + np.bincount(group, odds))[group]


def walk_forward(table: pd.DataFrame, kind: str, place: int, start: str, end: str) -> pd.DataFrame:
    """Predict the chart after each week from `start` to `end`, fitting only on charts already published by then."""
    part = table[table["kind"] == kind].reset_index(drop=True)
    won, rows = outcomes(part, place), []
    for week in sorted(part.loc[part["week"].between(start, end), "week"].unique()):
        # The chart of `week` itself settles the predictions made from the week before it.
        past = (part["week"] < week) & won.notna()
        if part.loc[past, "week"].nunique() < MIN_WEEKS:
            continue
        now = part[part["week"] == week]
        chance = NextWeek().fit(part[past], won[past]).predict(now)
        rows.append(now[["week", "kind", "title", "rank", "weeks"]].assign(chance=chance, won=won[now.index]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
