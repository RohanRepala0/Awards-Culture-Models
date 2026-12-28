"""Test a betting idea the same way every time, and refuse the shortcuts that make bad ideas look good.

An idea is a small TOML file. The check runs in stages, and each stage can stop it:

0. Is the data sound? A repeated row or an impossible price stops everything (`podium.audit`).
1. Is there enough data? Only prices are read, never results.
2. The oldest two thirds of the dates, after spread and fees.
3. The newest third of the contests, opened once, and only for an idea that made money in stage 2.

Every idea tested raises the bar for the next one, because trying many ideas makes a lucky one likely. The best verdict
is "worth paper testing". Nothing here says to bet real money.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .api import DATA, load_culture, load_history
from .audit import audit, fingerprint
from .backtest import exact_p_value
from .fees import all_in
from .power import smallest_edge

LOG = DATA / "ideas.csv"
COLUMNS = ["checked_utc", "name", "data", "fingerprint", "stage", "verdict", "bets", "dates", "profit_cents", "why",
           "data_version"]
FILES = {"awards": DATA / "history.csv", "culture": DATA / "culture.csv"}
AWARDS_HALF_SPREAD = 0.01  # the awards history has one price, not a bid and an ask
MIN_DATES = 10  # fewer groups than this and a bootstrap interval means little
# Ideas tried by hand on each data set, outside this log: 24 price bands on the awards history; on culture markets the
# Rotten Tomatoes and favorites tests, the Netflix #2, Billboard and Spotify first-day tests, and the Netflix model.
PRIOR = {"awards": 24, "culture": 6}
HORIZONS = {"awards": (1, 7, 30), "culture": (1, 3, 7)}
SIDES, PICKS = ("yes", "no", "either"), ("all", "favorite", "longshot")
TOO_SMALL, FAILED, GO, PASSED = "NOT ENOUGH DATA", "FAILED", "OPEN SEALED DATES NEXT", "WORTH PAPER TESTING"


class IdeaError(ValueError):
    """The idea cannot be tested as written."""


@dataclass(frozen=True)
class Idea:
    """A betting rule. Prices are in dollars, `expect` in cents of profit per $1 contract after costs."""

    name: str
    why: str = field(metadata={"label": True})
    data: str
    days: int
    expect: float = field(metadata={"label": True})
    side: str = "yes"
    pick: str = "all"
    min_price: float = 0.0
    max_price: float = 1.0
    max_spread: float = 0.10
    shows: tuple[str, ...] = ()
    since_days: int | None = None
    min_move: float | None = None
    max_move: float | None = None

    def __post_init__(self) -> None:
        def need(ok: bool, message: str) -> None:
            if not ok:
                raise IdeaError(message)

        need(bool(self.name.strip()) and bool(self.why.strip()), "name and why cannot be empty.")
        need(self.data in HORIZONS, f"data must be one of {', '.join(HORIZONS)}.")
        need(self.days in HORIZONS[self.data], f"days must be one of {HORIZONS[self.data]} for {self.data}.")
        need(self.side in SIDES, f"side must be one of {', '.join(SIDES)}.")
        need(self.pick in PICKS, f"pick must be one of {', '.join(PICKS)}.")
        need(0 <= self.min_price < self.max_price <= 1, "prices are in dollars: 0 <= min_price < max_price <= 1.")
        need(self.max_spread > 0, "max_spread must be above zero.")
        need(0 < self.expect < 100, "expect is the profit you hope for in cents per contract, above 0.")
        moves = self.min_move is not None or self.max_move is not None
        need(moves == (self.since_days is not None), "since_days needs min_move or max_move, and they need it.")
        if self.since_days is not None:
            need(self.since_days in HORIZONS[self.data] and self.since_days > self.days,
                 f"since_days must be an earlier horizon than days: one of {HORIZONS[self.data]}.")

    @property
    def fingerprint(self) -> str:
        """Identify the rule itself. Rewording its name or reason does not make it a new idea; anything else does."""
        rule = {k: v for k, v in asdict(self).items() if k not in ("name", "why", "expect")}
        rule["shows"] = sorted(rule["shows"])
        for key in ("min_price", "max_price", "max_spread", "min_move", "max_move"):
            rule[key] = None if rule[key] is None else round(float(rule[key]), 6)
        return hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest()[:12]


def read_idea(path: str | Path) -> Idea:
    """Read an idea file, refusing any setting it does not know."""
    try:
        raw = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise IdeaError(f"cannot read {path}: {error}") from error
    unknown = set(raw) - {f.name for f in fields(Idea)}
    if unknown:
        raise IdeaError(f"unknown setting: {', '.join(sorted(unknown))}.")
    try:
        return Idea(**{k: tuple(v) if k == "shows" and isinstance(v, list) else v for k, v in raw.items()})
    except TypeError as error:
        raise IdeaError(str(error).replace("Idea.__init__() ", "")) from error


def load(name: str) -> pd.DataFrame:
    """Return a data set with a bid and an ask on every row."""
    if name == "culture":
        return load_culture()
    table = load_history()
    table = table[~table["placeholder"].astype(bool)].copy()
    table["bid"] = (table["price"] - AWARDS_HALF_SPREAD).clip(lower=0)
    table["ask"] = (table["price"] + AWARDS_HALF_SPREAD).clip(upper=1)
    return table


def groups(table: pd.DataFrame, name: str) -> pd.Series:
    """Return what wins and loses together: a ceremony night, or a week of charts and scores."""
    return table["date"] if name == "awards" else table["date"].dt.to_period("W-SUN").dt.start_time


def seal_date(table: pd.DataFrame, name: str) -> pd.Timestamp:
    """Return the first sealed date, the same for every idea: about the newest third of a data set's contests.

    Whole nights or weeks are sealed together. Counting contests rather than weeks matters because Kalshi lists far more
    culture markets now than in 2023. (It first counted weeks; changed before any culture result was read.)
    """
    count = table.assign(group=groups(table, name)).groupby("group")["contest"].nunique().sort_index()
    before = count.cumsum().shift(fill_value=0) / count.sum()
    return pd.Timestamp(before.index[before >= 2 / 3][0])


def choose(idea: Idea, table: pd.DataFrame) -> pd.DataFrame:
    """Return the bets the rule would make. Results are carried along but never used to choose."""
    keys = ["contest", "candidate"]
    now = table[table["days_before"] == idea.days].copy()
    if idea.shows:
        unknown = set(idea.shows) - set(table["show"])
        if unknown:
            raise IdeaError(f"no such show: {', '.join(sorted(unknown))}. Try {', '.join(sorted(set(table['show'])))}.")
        now = now[now["show"].isin(idea.shows)]
    now["mid"] = (now["bid"] + now["ask"]) / 2
    now["move"] = 0.0
    if idea.since_days is not None:
        then = table[table["days_before"] == idea.since_days].drop_duplicates(keys).set_index(keys)
        # An empty early book has a mid of 50c that means nothing, so the same spread limit applies to both prices.
        then = then[then["ask"] - then["bid"] <= idea.max_spread + 1e-9]
        before = ((then["bid"] + then["ask"]) / 2).rename("before")
        now = now.join(before, on=keys)
        now = now[now["before"].notna()]
        now["move"] = now["mid"] - now["before"]
    yes = now.assign(side="yes", price=now["mid"], pays=now["ask"], won=now["won"].astype(float))
    no = now.assign(side="no", price=1 - now["mid"], pays=1 - now["bid"], won=1 - now["won"].astype(float),
                    move=-now["move"])
    bets = pd.concat({"yes": [yes], "no": [no], "either": [yes, no]}[idea.side])
    bets = bets[(bets["price"] >= idea.min_price - 1e-9) & (bets["price"] <= idea.max_price + 1e-9)
                & (bets["ask"] - bets["bid"] <= idea.max_spread + 1e-9) & (bets["pays"] < 1)]
    if idea.min_move is not None:
        bets = bets[bets["move"] >= idea.min_move - 1e-9]
    if idea.max_move is not None:
        bets = bets[bets["move"] <= idea.max_move + 1e-9]
    if idea.pick != "all":
        order = bets.sort_values(["contest", "price", "candidate", "side"],
                                 ascending=[True, idea.pick == "longshot", True, True])
        bets = order.drop_duplicates("contest")
    bets = bets.copy()
    bets["cost"] = [all_in(p, r) for p, r in zip(bets["pays"], bets["fee_rate"], strict=True)]
    bets["profit"] = bets["won"] - bets["cost"]
    bets["group"] = groups(bets, idea.data)
    return bets.reset_index(drop=True)


def interval(bets: pd.DataFrame, confidence: float, draws: int = 20000) -> tuple[float, float]:
    """Return the interval of the mean profit in cents, resampling whole groups."""
    per = bets.groupby("group")["profit"].agg(["sum", "size"]).to_numpy(float)
    if len(per) < 2:
        return float("-inf"), float("inf")
    rng, parts = np.random.default_rng(0), []
    for _ in range(10):
        parts.append(per[rng.integers(0, len(per), (draws // 10, len(per)))].sum(axis=1))
    total = np.concatenate(parts)
    low, high = np.quantile(100 * total[:, 0] / total[:, 1], [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(low), float(high)


def score(bets: pd.DataFrame, confidence: float) -> dict:
    """Return how a set of bets did, in cents per contract."""
    low, high = interval(bets, confidence)
    by_group = bets.groupby("group")["profit"].sum()
    total = bets["profit"].sum()
    return {
        "bets": len(bets), "dates": int(bets["group"].nunique()), "won": int(bets["won"].sum()),
        "needed": float(bets["cost"].sum()), "profit": 100 * float(bets["profit"].mean()),
        "before_costs": 100 * float((bets["won"] - bets["price"]).mean()), "low": low, "high": high,
        "p": exact_p_value(bets["cost"].to_numpy(), int(bets["won"].sum())),
        "without_best": 100 * float((total - by_group.max()) / max(1, (bets["group"] != by_group.idxmax()).sum())),
    }


def luck(idea: Idea, table: pd.DataFrame, bets: pd.DataFrame, draws: int = 2000) -> dict | None:
    """Compare the rule with bets picked at random at the same prices, within 5c, at the same time before the close.

    A rule that only names a price range has nothing to compare with, so it gets None. This is a yardstick, not part of
    the verdict: it treats bets as independent, so the range over whole dates stays the stricter test.
    """
    pool = choose(replace(idea, pick="all", since_days=None, min_move=None, max_move=None), table)
    if len(bets) > 0.8 * len(pool):
        return None
    profit, step = pool["profit"].to_numpy(), (pool["price"] / 0.05).round().to_numpy()
    rng, total = np.random.default_rng(0), np.zeros(draws)
    for value, count in (bets["price"] / 0.05).round().value_counts().items():
        same = profit[step == value]
        total += same[rng.integers(0, len(same), (draws, int(count)))].sum(axis=1)
    mean = total / len(bets)
    return {"profit": 100 * float(mean.mean()), "as_good": float((mean >= bets["profit"].mean() - 1e-12).mean())}


def read_log(path: Path = LOG) -> pd.DataFrame:
    """Return every stage ever run."""
    return pd.read_csv(path, dtype={"fingerprint": str}) if Path(path).exists() else pd.DataFrame(columns=COLUMNS)


def _record(path: Path, idea: Idea, stage: str, verdict: str, result: dict) -> None:
    row = {"checked_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"), "name": idea.name, "data": idea.data,
           "fingerprint": idea.fingerprint, "stage": stage, "verdict": verdict, "bets": result["bets"],
           "dates": result["dates"], "profit_cents": round(result["profit"], 2), "why": idea.why,
           "data_version": fingerprint(FILES[idea.data])}
    pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", index=False, header=not Path(path).exists())


def _power(bets: pd.DataFrame, confidence: float) -> dict:
    """Return the smallest edge the bets could show, in cents, from prices alone."""
    if bets.empty:
        return {"bets": 0, "dates": 0, "best": float("inf"), "worst": float("inf")}
    price, count = float(bets["cost"].mean()), bets["group"].nunique()
    return {"bets": len(bets), "dates": int(count), "best": 100 * smallest_edge(len(bets), price, confidence),
            "worst": 100 * smallest_edge(count, price, confidence)}


def check(idea: Idea, open_sealed: bool = False, table: pd.DataFrame | None = None, log: Path = LOG) -> dict:
    """Run the next stage of an idea and record it.

    Returns the verdict with everything needed to explain it. The sealed dates stay out of the result until opened.
    """
    table = load(idea.data) if table is None else table
    past = read_log(log)
    mine = past[past["fingerprint"] == idea.fingerprint]
    tested = past[(past["data"] == idea.data) & (past["stage"] == "early")]["fingerprint"]
    ideas = PRIOR[idea.data] + len(set(tested) | {idea.fingerprint})
    confidence = 1 - 0.05 / ideas
    cut = seal_date(table, idea.data)
    faults = audit(table, idea.data, cut)
    if faults:
        raise IdeaError("the data has faults, so no test on it can be trusted.\n  " + "\n  ".join(faults))
    bets = choose(idea, table)
    early, sealed = bets[bets["date"] < cut], bets[bets["date"] >= cut]
    power = _power(bets, confidence)
    out = {"idea": idea, "ideas": ideas, "confidence": confidence, "cut": cut, "power": power,
           "sealed_bets": len(sealed)}

    if open_sealed:
        ran = mine[mine["stage"] == "early"]
        if ran.empty:
            raise IdeaError("Run the check without --open-sealed first.")
        if ran["verdict"].iloc[-1] != GO:
            raise IdeaError("This idea failed on the older dates, so the sealed dates stay closed.")
        if (mine["stage"] == "sealed").any():
            raise IdeaError(f"The sealed dates were already opened for this rule: {mine['verdict'].iloc[-1]}. "
                            "They only count once.")
        out |= {"early": score(early, confidence), "sealed": score(sealed, confidence), "all": score(bets, confidence),
                "luck": luck(idea, table, bets)}
        every = out["all"]
        reasons = [text for bad, text in (
            (out["sealed"]["profit"] <= 0, "it lost money on the sealed dates"),
            (every["low"] <= 0, "the range over all dates still includes losing money"),
            (every["p"] >= 0.05 / ideas, "that many wins could still be luck"),
        ) if bad]
        out |= {"stage": "sealed", "verdict": FAILED if reasons else PASSED, "reasons": reasons}
        _record(log, idea, "sealed", out["verdict"], out["sealed"])
        return out

    few = min(early["group"].nunique(), 2 * sealed["group"].nunique()) < MIN_DATES
    if (power["best"] > idea.expect or few) and not (mine["stage"] == "early").any():
        # No result has been read, so this does not count as a tested idea.
        reason = (f"only {power['bets']} bets on {power['dates']} separate dates" if few else
                  f"it could only show an edge of {power['best']:.1f}c or more, and you hope for {idea.expect:g}c")
        return out | {"stage": "size", "verdict": TOO_SMALL, "reasons": [reason]}
    out |= {"early": score(early, confidence), "luck": luck(idea, table[table["date"] < cut], early)}
    lost = out["early"]["profit"] <= 0
    out |= {"stage": "early", "verdict": FAILED if lost else GO,
            "reasons": ["it lost money on the older dates after costs"] if lost else []}
    if mine[mine["stage"] == "early"].empty:
        _record(log, idea, "early", out["verdict"], out["early"])
    return out


def explain(result: dict) -> str:
    """Return the check as a short plain report."""
    idea, power = result["idea"], result["power"]
    lines = [f"{idea.name}: {result['verdict']}", *(f"  because {r}" for r in result["reasons"]), ""]
    lines.append(f"Size    {power['bets']} bets on {power['dates']} separate {_unit(idea)}s "
                 f"({result['sealed_bets']} bets sealed, from {result['cut']:%Y-%m-%d})")
    if power["bets"]:
        lines.append(f"        smallest edge it could show: {power['best']:.1f}c if every bet were independent, "
                     f"{power['worst']:.1f}c if each {_unit(idea)} were one bet")
        if power["best"] <= idea.expect < power["worst"]:
            lines.append(f"        your {idea.expect:g}c is in between, so a real edge could still be missed")
    for key, label in (("early", "Older"), ("sealed", "Sealed"), ("all", "All")):
        if key in result:
            r = result[key]
            lines.append(f"{label:<7} {r['profit']:+.1f}c a contract after costs [{r['low']:+.1f}, {r['high']:+.1f}], "
                         f"{r['before_costs']:+.1f}c before; won {r['won']} of {r['bets']}, needed {r['needed']:.1f}; "
                         f"{r['without_best']:+.1f}c without its best {_unit(idea)}")
    if result.get("luck"):
        lines.append(f"Luck    random bets at the same prices made {result['luck']['profit']:+.1f}c, and did at least "
                     f"as well {100 * result['luck']['as_good']:.0f}% of the time")
    if "early" in result:
        lines.append(f"Bar     range is {100 * result['confidence']:.1f}%, not 95%: this is idea number "
                     f"{result['ideas']} on {idea.data} data")
    if result["verdict"] == GO:
        lines += ["", "Commit data/ideas.csv, then run it again with --open-sealed. The sealed dates open once."]
    if result["verdict"] == PASSED:
        lines += ["", "Freeze the rule and paper test it on new events before risking money."]
    return "\n".join(lines)


def _unit(idea: Idea) -> str:
    return "night" if idea.data == "awards" else "week"
