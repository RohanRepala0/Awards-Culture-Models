"""Who makes money on award markets, makers or takers? Measured from Kalshi's public tape of settled markets."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from .contests import CEREMONIES, from_kalshi
from .fees import KALSHI_RATE, taker_fee
from .http import fetch_json
from .sources.kalshi import API

PHASES = ("before", "day of", "live")


def phase_starts(day: date) -> tuple[datetime, datetime]:
    """Return when the show's date begins and the start of its live phase, both UTC, for a US evening show.

    23:00 UTC is the earliest of the shows' start times (7pm Eastern in summer time), so no result known on air is
    counted as pre-show trading.
    """
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    return midnight, midnight + timedelta(hours=23)


def load_event(event_ticker: str, top: int = 5, pages: int = 2) -> pd.DataFrame:
    """Return the latest trades of each phase for an event's most traded markets.

    Each phase is sampled separately (up to `pages` thousand trades per market), so a frantic final hour cannot
    crowd out the weeks before it. Markets are chosen by volume, never by result.
    """
    contest = from_kalshi(event_ticker)
    show, _, year = contest.split("/")
    start, live = (int(t.timestamp()) for t in phase_starts(CEREMONIES[(show, int(year))]))
    windows = {"before": f"max_ts={start}", "day of": f"min_ts={start}&max_ts={live}", "live": f"min_ts={live}"}
    markets = fetch_json(f"{API}/historical/markets?event_ticker={event_ticker}&limit=1000", cache=True)["markets"]
    markets = sorted(
        (m for m in markets if m["result"] in ("yes", "no")), key=lambda m: -float(m["volume_fp"])
    )[:top]
    rows = []
    for market in markets:
        for phase, window in windows.items():
            cursor = ""
            for _ in range(pages):
                page = fetch_json(
                    f"{API}/historical/trades?ticker={market['ticker']}&limit=1000&{window}{cursor}", cache=True
                )
                rows += [
                    {
                        "contest": contest, "market": market["ticker"], "phase": phase, "time": t["created_time"],
                        "yes_price": float(t["yes_price_dollars"]), "contracts": float(t["count_fp"]),
                        "taker_yes": t["taker_outcome_side"] == "yes", "yes_won": market["result"] == "yes",
                    }
                    for t in page["trades"] if not t["is_block_trade"]
                ]
                if not page.get("cursor"):
                    break
                cursor = f"&cursor={page['cursor']}"
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["time"] = pd.to_datetime(frame["time"], utc=True, format="ISO8601")
    return frame


def add_results(trades: pd.DataFrame, markout: str = "1h") -> pd.DataFrame:
    """Add, per $1 contract, the maker's profit at settlement and against the price `markout` later.

    The markout says whether the maker was run over. It is far less noisy than settlement, where one upset can
    decide the sign. It is missing when nothing traded within a day after the markout time.
    """
    out = trades.sort_values("time").reset_index(drop=True)
    sign = np.where(out["taker_yes"], 1.0, -1.0)
    out["taker_price"] = np.where(out["taker_yes"], out["yes_price"], 1 - out["yes_price"])
    out["maker_settle"] = sign * (out["yes_price"] - out["yes_won"].astype(float))
    later = out[["time", "market", "yes_price"]].rename(columns={"yes_price": "later"})
    probe = out.assign(row=out.index, time=out["time"] + pd.Timedelta(markout))[["time", "market", "row"]]
    joined = pd.merge_asof(probe, later, on="time", by="market", direction="forward", tolerance=pd.Timedelta("1D"))
    out["maker_markout"] = sign * (out["yes_price"] - joined.set_index("row")["later"])
    out["fee"] = taker_fee(out["taker_price"], KALSHI_RATE)
    out["taker_net"] = -out["maker_settle"] - out["fee"]
    return out


def summarize(trades: pd.DataFrame, by: str | list[str] = "phase", draws: int = 2000) -> pd.DataFrame:
    """Return cents per contract by group. Every contest counts equally; intervals resample whole contests."""
    rng, rows = np.random.default_rng(0), []
    for name, group in trades.groupby(by, observed=True):
        row = {"group": name, "contests": group["contest"].nunique(), "trades": len(group)}
        for column in ("maker_markout", "maker_settle", "taker_net"):
            valid = group[group[column].notna()]
            weighted = (valid[column] * valid["contracts"]).groupby(valid["contest"]).sum()
            means = 100 * (weighted / valid.groupby("contest")["contracts"].sum()).to_numpy()
            sample = means[rng.integers(0, len(means), (draws, len(means)))].mean(axis=1)
            row[column] = means.mean()
            # Resampling a handful of contests gives an interval that looks precise and means nothing.
            bounds = "[{:.2f}, {:.2f}]".format(*np.quantile(sample, [0.025, 0.975]))
            row[f"{column}_ci"] = bounds if len(means) >= 5 else "too few"
        rows.append(row)
    return pd.DataFrame(rows)
