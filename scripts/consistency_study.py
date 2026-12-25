"""Do prices within one event ever contradict each other by more than the fees? That would be a locked-in profit.

Uses the hourly quotes `routine_study.py` downloads: one look per event, a day or three before close. Fees are per
contract without Kalshi's rounding, so the count is generous. Two checks:

- Temperature brackets: exactly one wins, so buying YES on all, or NO on all, must not have a sure profit.
- "Above X" ladders: YES on a lower level plus NO on a higher one always pays at least $1, so must not cost less. The
  levels must differ, because some events list cities instead.

The bid and ask are hourly closes, not a full order book, so a hit is a lead to check live, not a proven trade.
"""

import numpy as np
import pandas as pd
from routine_study import add_quotes, list_markets, patiently

from podium.fees import KALSHI_RATE, all_in
from podium.sources.kalshi import API


def levels(series: list[str]) -> dict[str, tuple[str, float]]:
    out = {}
    for name in series:
        cursor = ""
        for _ in range(6):
            page = patiently(f"{API}/markets?series_ticker={name}&status=settled&limit=1000{cursor}")
            out |= {m["ticker"]: (m.get("strike_type"), m.get("floor_strike")) for m in page["markets"]}
            if not page.get("cursor"):
                break
            cursor = f"&cursor={page['cursor']}"
    return out


if __name__ == "__main__":
    listed = list_markets()
    size = listed.groupby("event")["ticker"].size()
    table = add_quotes(listed)
    strikes = levels(sorted(table["series"].unique()))
    table["kind"] = [strikes[t][0] for t in table["ticker"]]
    table["level"] = [strikes[t][1] for t in table["ticker"]]
    yes = table["ask"].where(table["ask"].between(0.01, 0.99))
    no = (1 - table["bid"]).where(table["bid"].between(0.01, 0.99))
    table["buy_yes"] = [all_in(p, KALSHI_RATE) if np.isfinite(p) else np.nan for p in yes]
    table["buy_no"] = [all_in(p, KALSHI_RATE) if np.isfinite(p) else np.nan for p in no]
    found = []
    for event, group in table.groupby("event"):
        base = {"event": event, "date": group["date"].iloc[0]}
        if group["series"].iloc[0].startswith(("KXHIGH", "KXLOWT")) and len(group) == size[event]:
            # Markets nobody bids for can be left out when buying NO: at most one of the rest loses.
            sold = group["buy_no"].dropna()
            found.append(base | {"check": "all YES", "profit": 1 - group["buy_yes"].sum(skipna=False)})
            found.append(base | {"check": "all NO", "profit": len(sold) - 1 - sold.sum() if len(sold) > 1 else np.nan})
        elif (group["kind"] == "greater").all() and group["level"].is_unique and len(group) > 1:
            ladder = group.sort_values("level")
            cheapest = ladder["buy_yes"].cummin().shift()
            found.append(base | {"check": "ladder", "profit": (1 - cheapest - ladder["buy_no"]).max()})
    found = pd.DataFrame(found).dropna()
    for check, part in found.groupby("check"):
        hits = part[part["profit"] > 0]
        print(f"{check:<8} {len(part):>5} events, best {100 * part['profit'].max():+.1f}c, median "
              f"{100 * part['profit'].median():+.1f}c, locked-in profit in {len(hits)}")
        print(hits.sort_values("profit", ascending=False).head(8).to_string(index=False) if len(hits) else "")
