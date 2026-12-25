"""MCP server, so an agent can use the toolkit. Read-only: no tool places or records a bet.

    claude mcp add podium -- podium-mcp
"""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from . import api
from .backtest import backtest as run_backtest
from .backtest import calibration as run_calibration
from .models import LogitBettor
from .scan import align, fair_values, hedged_pairs, value_bets

server = FastMCP("podium")


def _records(table) -> list[dict]:
    return json.loads(table.to_json(orient="records", date_format="iso"))


@server.tool()
def scan(shows: list[str], min_edge: float = 0.02) -> dict:
    """Compare live prices across venues for shows such as 'oscars', 'golden-globes', 'nfl' or 'nfl-draft'."""
    quotes, notes = api.live_quotes(shows=shows)
    if quotes.empty:
        return {"notes": notes, "value_bets": [], "hedged_pairs": []}
    aligned = align(quotes)
    return {
        "notes": notes,
        "value_bets": _records(value_bets(aligned, min_edge)),
        "hedged_pairs": _records(hedged_pairs(aligned)),
    }


@server.tool()
def fair_prices(shows: list[str]) -> dict:
    """Return each venue's fair probability for every candidate above 2%."""
    quotes, notes = api.live_quotes(shows=shows)
    if quotes.empty:
        return {"notes": notes, "prices": []}
    table = fair_values(align(quotes))
    table = table[table["fair"].fillna(0) >= 0.02]
    return {"notes": notes, "prices": _records(table[["contest", "key", "venue", "bid", "ask", "fair"]])}


@server.tool()
def backtest(days_before: int = 7, min_edge: float = 0.03) -> dict:
    """Walk the favourite-longshot model forward over settled contests, 1, 7 or 30 days before each show."""
    return run_backtest(LogitBettor(min_edge=min_edge), api.load_history(days_before)).summary


@server.tool()
def calibration(days_before: int = 7) -> list[dict]:
    """Return how often candidates won in each price band, 1, 7 or 30 days before the show."""
    return _records(run_calibration(api.load_history(days_before)))


def main() -> None:
    """Serve over stdio."""
    server.run()
