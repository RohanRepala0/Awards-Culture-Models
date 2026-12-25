"""The operations the command line and the MCP server share."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .http import FetchError
from .sources import SOURCES, NovigCredentialsMissing

DATA = Path(__file__).resolve().parent.parent / "data"


def load_history(days_before: int | None = None) -> pd.DataFrame:
    """Return the settled-market dataset, optionally at one horizon."""
    data = pd.read_csv(DATA / "history.csv", parse_dates=["date"])
    data = data[data["price"].notna()]
    return data if days_before is None else data[data["days_before"] == days_before].reset_index(drop=True)


def load_culture() -> pd.DataFrame:
    """Return Kalshi's settled chart, streaming, album-sales and review markets, with the bid and ask on each day."""
    return pd.read_csv(DATA / "culture.csv", parse_dates=["date"])


def load_nominees() -> pd.DataFrame:
    """Return the Oscar nominees with their precursor wins."""
    return pd.read_csv(DATA / "oscar_precursors.csv")


def live_quotes(venues: list[str] | None = None, shows: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return live quotes and a note on every venue or series that could not be read."""
    names = venues or list(SOURCES)
    notes: list[str] = []

    def read(name: str):
        source = SOURCES[name]()
        try:
            return source, source.quotes(shows)
        except (NovigCredentialsMissing, FetchError) as error:
            notes.append(f"{name}: {error}")
            return source, None

    with ThreadPoolExecutor(len(names)) as pool:
        results = list(pool.map(read, names))
    frames = []
    for source, frame in results:
        if getattr(source, "failed", None):
            notes.append(f"{source.name}: no answer for {', '.join(source.failed)}")
        if frame is not None and len(frame):
            frames.append(frame)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), notes
