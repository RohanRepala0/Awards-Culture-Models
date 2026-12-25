"""Paper trading: record intended bets, settle them later. Nothing here can place a real order.

Two rules come from the execution layer of georgedouzas/sports-betting (MIT): a bet has an identity, so running
the same scan twice cannot double a position, and it carries a worst acceptable price.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

COLUMNS = ["placed_at", "strategy", "contest", "candidate", "venue", "market_id", "limit", "cost", "contracts",
           "probability", "won", "profit"]
TEXT = ["placed_at", "strategy", "contest", "candidate", "venue", "market_id"]


class Ledger:
    """A CSV of paper bets."""

    def __init__(self, path: str | Path = "paper_ledger.csv") -> None:
        self.path = Path(path)

    def read(self) -> pd.DataFrame:
        """Return every bet recorded so far."""
        if self.path.exists():
            return pd.read_csv(self.path, dtype=dict.fromkeys(TEXT, str))
        return pd.DataFrame(columns=COLUMNS)

    def _write(self, table: pd.DataFrame) -> None:
        partial = self.path.with_suffix(".tmp")
        table.to_csv(partial, index=False)
        partial.replace(self.path)

    def place(
        self, bets: pd.DataFrame, bankroll: float, stake: float = 0.01, strategy: str = "consensus"
    ) -> pd.DataFrame:
        """Record new bets, skipping any this strategy already holds. Returns only the new ones."""
        table = self.read()
        mine = table[table["strategy"] == strategy]
        held = set(zip(mine["contest"], mine["candidate"], mine["venue"], strict=True))
        rows = []
        for bet in bets.to_dict("records"):
            identity = (bet["contest"], bet["candidate"], bet["venue"])
            if identity in held:
                continue
            held.add(identity)
            contracts = bankroll * stake / bet["cost"]
            if pd.notna(bet.get("ask_size")):
                contracts = min(contracts, bet["ask_size"])  # no filling more than is on offer
            if contracts >= 1:
                rows.append({
                    "placed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "strategy": strategy,
                    "contest": bet["contest"], "candidate": bet["candidate"], "venue": bet["venue"],
                    "market_id": bet["market_id"], "limit": bet["ask"], "cost": bet["cost"],
                    "contracts": int(contracts), "probability": bet["probability"], "won": None, "profit": None,
                })
        new = pd.DataFrame(rows, columns=COLUMNS)
        if len(new):
            self._write(new if table.empty else pd.concat([table, new], ignore_index=True))
        return new

    def settle(self, contest: str, winner: str) -> pd.DataFrame:
        """Mark a contest's open bets won or lost and return them. `winner` must match the ledger's spelling."""
        table = self.read()
        mask = table["contest"].eq(contest) & table["won"].isna()
        won = table.loc[mask, "candidate"].eq(winner).astype(float)
        table.loc[mask, "won"] = won
        table.loc[mask, "profit"] = (won - table.loc[mask, "cost"].astype(float)) * table.loc[mask, "contracts"]
        if mask.any():
            self._write(table)
        return table[mask]
