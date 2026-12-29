"""Check the data before trusting a test run on it.

A test can follow every rule and still be wrong because a row is repeated, a price came from after the answer was known,
or a result was recorded wrongly. These checks read every row and say exactly what is affected. `reconcile` goes further
and compares recorded winners with a source that is not the exchange, because two copies of one source always agree.

The checks are adapted from Kitty Research Lab's sports-research-skills (MIT), rewritten for prices and contests.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .api import DATA

KEYS = ["contest", "candidate", "days_before"]
# Shows where two winners in one contest would be a fault. Sales and review scores are ladders, where many levels win.
ONE_WINNER = {"billboard", "spotify", "netflix"}
LEAK = 4  # times the correlation that chance alone would give
MIN_LEAK_CONTESTS = 100
CHARTS = {"KXNETFLIXRANKMOVIE": ("US", "movie"), "KXNETFLIXRANKSHOW": ("US", "show"),
          "KXNETFLIXRANKMOVIEGLOBAL": ("world", "movie"), "KXNETFLIXRANKSHOWGLOBAL": ("world", "show")}


def fingerprint(path: str | Path) -> str:
    """Return a short hash of a file, to show later which version of the data a test read."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _names(values) -> str:
    values = sorted({str(v) for v in values})
    return ", ".join(values[:3]) + (f" and {len(values) - 3} more" if len(values) > 3 else "")


def audit(table: pd.DataFrame, name: str, sealed_from: pd.Timestamp | None = None) -> list[str]:
    """Return every fault found, or an empty list. Each names what it affects.

    Rows from `sealed_from` on are left out of the one check that compares prices with results.
    """
    faults = []

    def found(bad: pd.Series, text: str) -> None:
        if bad.any():
            faults.append(f"{text}: {int(bad.sum())} rows, in {_names(table.loc[bad, 'contest'])}")

    needed = [*KEYS, "date", "show", "bid", "ask", "fee_rate", "won"]
    found(table[needed].isna().any(axis=1), "missing values")
    found(table.duplicated(KEYS, keep=False), "the same candidate listed twice at one time")
    found((table["bid"] < 0) | (table["ask"] > 1) | (table["bid"] > table["ask"]), "impossible prices")
    found(~table["won"].isin([0, 1]), "a result that is neither won nor lost")
    found(table["days_before"] <= 0, "a price from after the close")
    found(table.groupby(["contest", "candidate"])["won"].transform("nunique") > 1, "a result that changes between rows")
    found(table.groupby("contest")["date"].transform("nunique") > 1, "a contest with more than one date")
    single = table["show"].isin(ONE_WINNER) | (name == "awards")
    winners = table["candidate"].where(table["won"] == 1).groupby(table["contest"]).transform("nunique")
    found(single & (winners > 1), "more than one winner")

    # A copy under another name has the same date, field, prices and results. Prices must vary, or empty books match.
    copies: dict[tuple, list[str]] = {}
    ordered = table.sort_values(["contest", "days_before", "candidate"])
    fields = [ordered[c].tolist() for c in ("contest", "date", "candidate", "days_before", "bid", "ask", "won")]
    listed: dict[str, list[tuple]] = {}
    for contest, *row in zip(*fields, strict=True):
        listed.setdefault(contest, []).append(tuple(row))
    for contest, rows in listed.items():
        if len({row[3] for row in rows}) > 2:
            copies.setdefault(tuple(rows), []).append(contest)
    faults += [f"one contest under several names: {_names(same)}" for same in copies.values() if len(same) > 1]

    # What a price did earlier may hint at what the last price missed, but only faintly. A strong link means that the
    # earlier data had already seen the result. The size is not reported, since that would half answer an idea. Each
    # contest counts once, at its price nearest 50c: fifteen levels of one album's sales are not fifteen facts.
    older = table if sealed_from is None else table[table["date"] < sealed_from]
    mid = older.assign(mid=(older["bid"] + older["ask"]) / 2).drop_duplicates(KEYS)
    wide = mid.pivot(index=["contest", "candidate"], columns="days_before", values="mid")
    won = mid.groupby(["contest", "candidate"])["won"].first()
    days = sorted(wide.columns)
    for now, then in zip(days, days[1:], strict=False):
        both = wide[[now, then]].dropna()
        both = both[both[now].between(0.05, 0.95)]
        both = both.loc[(both[now] - 0.5).abs().sort_values(kind="stable").index]
        both = both[~both.index.get_level_values("contest").duplicated()]
        move, missed = both[now] - both[then], won.reindex(both.index) - both[now]
        if len(both) >= MIN_LEAK_CONTESTS and move.std() > 0 and missed.std() > 0:
            if abs(np.corrcoef(move, missed)[0, 1]) > LEAK / np.sqrt(len(both)):
                faults.append(f"prices {then} days out know too much about the result; check their time stamps")
    return faults


def _outcome(ours: list[str], truth: str | None, key) -> str:
    """Say whether a recorded winner agrees with the other source. Unknown is never counted as agreement."""
    if not truth:
        return "unknown: not in the other source"
    if not ours:
        return "no listed candidate won"
    left, right = key(ours[0]), key(truth)
    if len(ours) == 1 and left == right:
        return "match"
    return "check by hand" if set(left.split()) & set(right.split()) else "MISMATCH"


def reconcile_oscars(history: pd.DataFrame, nominees: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare the Oscar winners in the price history with an independent list of Oscar results."""
    from .netflix import title_key

    nominees = pd.read_csv(DATA / "oscar_precursors.csv") if nominees is None else nominees
    truth = nominees[nominees["won"] == 1].groupby("contest")["candidate"].first()
    rows = []
    for contest, part in history[history["show"] == "oscars"].groupby("contest"):
        ours, real = part.loc[part["won"] == 1, "candidate"].unique().tolist(), truth.get(contest)
        # The market may add the film to a person's name, so its first part is compared.
        short = [re.split(r" [-–] ", w)[0] for w in ours]
        rows.append({"contest": contest, "recorded": "; ".join(ours), "other_source": real,
                     "outcome": _outcome(short, real, title_key)})
    return pd.DataFrame(rows)


def reconcile_netflix(culture: pd.DataFrame, countries: pd.DataFrame, world: pd.DataFrame) -> pd.DataFrame:
    """Compare Kalshi's weekly Netflix winners with the charts that Netflix publishes."""
    from .netflix import KINDS, title_key

    us = countries[(countries["country_iso2"] == "US") & (countries["weekly_rank"] == 1)]
    us = us.assign(kind=us["category"].map(KINDS), area="US")
    # Netflix splits the world list by language. Kalshi's rules do not say which list counts, but every one of the 87
    # settled weeks with a winner followed the English one, even when a title in another language was watched more.
    world = world[(world["weekly_rank"] == 1) & world["category"].str.endswith("(English)")]
    world = world.assign(kind=np.where(world["category"].str.startswith("Films"), "movie", "show"), area="world")
    charts = pd.concat([us, world])
    charts["title"] = charts["season_title"].fillna(charts["show_title"])
    truth = charts.set_index(["area", "kind", "week"])["title"].to_dict()
    rows = []
    for (series, contest), part in culture[culture["series"].isin(CHARTS)].groupby(["series", "contest"]):
        week = part["date"].iloc[0] - pd.Timedelta(days=1)
        week -= pd.Timedelta(days=(week.weekday() + 1) % 7)  # the Sunday that ends the chart week
        ours = part.loc[part["won"] == 1, "candidate"].unique().tolist()
        real = truth.get((*CHARTS[series], f"{week:%F}"))
        rows.append({"contest": contest, "recorded": "; ".join(ours), "other_source": real,
                     "outcome": _outcome(ours, real, title_key)})
    return pd.DataFrame(rows)


# A market on the artist instead of the song. Its winner, Taylor Swift, had that week's number one, "Patient Zero".
ARTIST_MARKETS = {"KXTOPSONG-26OCT10B"}


def read_number_ones(text: str, year: int) -> dict[pd.Timestamp, str]:
    """Return the number one for each chart date in a Wikipedia list, whose cells may cover several weeks."""
    start = text.index("Issue date")
    found, left, title = {}, 0, None
    for row in re.split(r"\n\|-[^\n]*", text[start:])[1:]:
        date = re.search(r'!\s*scope="?row"?[^\n]*?\|\s*(?:\{\{dts\|)?([A-Z][a-z]+ \d{1,2})', row)
        if not date:
            continue
        if left:
            left -= 1
        else:
            cells = [c for c in re.findall(r"^\|(?!\})(.*)$", row[date.end():], re.M) if "cite" not in c]
            cell = next((c for c in cells if re.search(r"\"|''", re.sub(r'\w+="[^"]*"', "", c))), "")
            span = re.search(r'rowspan="?(\d+)', cell)
            left = int(span.group(1)) - 1 if span else 0
            words = re.sub(r'\w+="[^"]*"', "", cell)
            words = re.sub(r"\{\{[^}]*\}\}", "", re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", words))
            named = re.search(r"\"(.+)\"|''(.+)''", words)
            title = (named.group(1) or named.group(2)).strip() if named else None
        if title:
            found[pd.Timestamp(f"{date.group(1)} {year}")] = title
    return found


def fetch_number_ones(kind: str, year: int) -> dict[pd.Timestamp, str]:
    """Read one year of Billboard number ones from Wikipedia (CC BY-SA 4.0), which cites Billboard's own charts."""
    from urllib.parse import quote

    from .http import fetch_json

    page = {"song": "List of Billboard Hot 100 number ones of", "album": "List of Billboard 200 number-one albums of"}
    url = "https://en.wikipedia.org/w/api.php?action=parse&prop=wikitext&format=json&redirects=1&page="
    finished = year < pd.Timestamp.now().year  # last year's list no longer changes
    text = fetch_json(url + quote(f"{page[kind]} {year}"), cache=finished)["parse"]["wikitext"]["*"]
    return read_number_ones(text, year)


def reconcile_billboard(culture: pd.DataFrame, truth: dict[str, dict[pd.Timestamp, str]]) -> pd.DataFrame:
    """Compare Kalshi's weekly #1 song and album with those lists, for the chart dated the Saturday after the close."""
    from .netflix import title_key

    def key(name: str) -> str:
        return title_key(re.sub(r"\s*\([^)]*\)| by [^()]*$", "", name))

    rows = []
    for series, kind in (("KXTOPSONG", "song"), ("KXTOPALBUM", "album")):
        for contest, part in culture[culture["series"] == series].groupby("contest"):
            closed = part["date"].iloc[0]
            chart = closed + pd.Timedelta(days=(5 - closed.weekday()) % 7)
            ours, real = part.loc[part["won"] == 1, "candidate"].unique().tolist(), truth[kind].get(chart)
            rows.append({"contest": contest, "chart": f"{chart:%F}", "recorded": "; ".join(ours), "other_source": real,
                         "outcome": "match, read by hand" if contest in ARTIST_MARKETS else _outcome(ours, real, key)})
    return pd.DataFrame(rows)


class DataFault(ValueError):
    """The rows behind a study cannot be trusted."""


def guard(table: pd.DataFrame, key: list[str], quotes: list[tuple[str, str]], won: str | None = None,
          one_winner: str | None = None) -> None:
    """Stop a study when its rows are repeated, its prices impossible or its results unclear.

    `quotes` names (bid, ask) columns, where a missing quote is allowed. `one_winner` names the column whose groups can
    have one winner at most.
    """
    faults = []
    if table.empty:
        faults.append("no rows at all")
    if table.duplicated(key).any():
        faults.append(f"repeated rows: {_names(table.loc[table.duplicated(key), key[0]])}")
    for bid, ask in quotes:
        both = table[[bid, ask]].dropna()
        bad = (both[bid] < 0) | (both[ask] > 1) | (both[bid] > both[ask] + 1e-9)
        if bad.any():
            faults.append(f"impossible prices in {bid}/{ask}: {_names(table.loc[bad.index[bad], key[0]])}")
    if won and not table[won].astype(float).isin([0, 1]).all():
        faults.append(f"results that are neither won nor lost in {won}")
    if won and one_winner and (table[won].astype(float).groupby(table[one_winner]).sum() > 1).any():
        faults.append(f"more than one winner in a {one_winner}")
    if faults:
        raise DataFault("; ".join(faults))


def guard_first_day(markets: pd.DataFrame, have: dict[str, dict], step: int = 600, hours: int = 24) -> None:
    """Stop a first-day study when a listing, quote or trade could not be real or falls outside the first day."""
    guard(markets.assign(won=markets["result"].map({"yes": 1.0, "no": 0.0})), ["ticker"], [], "won", "event")
    faults = []
    if (markets["closed"] <= markets["opened"]).any():
        faults.append("a market that closed before it opened")
    for ticker in markets["ticker"]:
        if ticker not in have:
            faults.append(f"{ticker}: no prices downloaded")
            continue
        marks, trades = have[ticker]["marks"], have[ticker]["trades"]
        if any(not 0 <= k * step <= hours * 3600 or not 0 <= bid <= ask <= 1 for k, bid, ask in marks):
            faults.append(f"{ticker}: impossible quote")
        if len({k for k, _, _ in marks}) != len(marks):
            faults.append(f"{ticker}: repeated quote")
        if any(not 0 <= at <= hours * 3600 or not 0 < price < 1 or size <= 0 for at, price, size in trades):
            faults.append(f"{ticker}: impossible trade")
    if faults:
        raise DataFault(f"{len(faults)} faults: " + "; ".join(faults[:5]))
