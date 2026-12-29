"""Are titles on Kalshi's "#2 on Netflix" markets overpriced on the day the market opens, and has the gap closed?

The idea and the selling rule come from github.com/taytay135792/kalshi-netflix-data, which reports about +15c a contract
on December 2025 to December 2026. Its author chose the rule on most of those same weeks. This is an independent rebuild
with this project's checks; no code is copied. Design fixed on 25 December 2026, before downloading any price for it:

- Markets: the weekly #2 US show and movie ("us"), which the author used, and the weekly #2 worldwide show and movie
  ("global"), which the author did not. Global is the fresh test of the same idea.
- Titles: those listed within an hour of the event's first market. Only the event's first 24 hours.
- MAIN, resting offers, the author's rule: every 10 minutes offer to sell YES at 0.65 x mid + 10c, rounded up, and at
  least 1c above the bid. An offer fills only when a real buyer pays more than it: at most 5 contracts per trade and 25
  per title. Maker fee charged at 0.0175 x p x (1 - p), though these series list none. Hold to settlement.
- Taker check: could someone just sell at once? The first time, at a 10-minute mark, the bid is at or above that same
  offer price with a spread of at most 10c, sell one contract at the bid and pay the taker fee. One sale per title.
- Profit is per contract. Intervals resample whole chart weeks, because the markets in one week share titles.
- The bar is a 98.75% interval, not 95%: this is the fourth idea tried on culture markets.
- Sealed: the newest third of the weeks, opened with `--holdout` after the older result is recorded. The author has seen
  the US ones, so only the global ones are fresh.
- Pass: MAIN makes money on older US, sealed US and global separately, and the range over everything is above zero.
- What it can show: about 56 weeks reveal roughly 15c a contract or more, just enough to confirm the claim, not less.

Has it been patched? If traders closed a real gap, profit was there early and shrank. Fixed in advance: compare MAIN in
the first and second half of the weeks opened. Call it patched only if the first half is above zero and the drop's own
95% range excludes zero. `--patched` asks the same of culture favorites: price gap and spread by half-year, older dates
only, so nothing sealed is read.

Older weeks (before 17 August 2026), recorded before the rest were opened. Offers: US +8.0c a contract [-1.1, 16.4] on
36 weeks; global -16.0c [-32.3, 1.5] on 22 weeks; together +2.4c [-7.8, 11.9]. First half +1.5c, second half +3.2c,
change [-13.2, 18.3]. Selling at once: US +9.4c [-11.8, 29.9] on 39 sales, global -6.7c on 13.

Result: failed. Sealed US +8.5c [-4.6, 21.1], sealed global -26.3c [-52.3, 1.4], everything +1.5c [-6.5, 9.1].

Correction, 29 December 2026, written before reading any result it changes. An independent review found that asking for
exactly one winner dropped events won by a title Kalshi had not listed. Every listed title lost there, so leaving
them out made selling look worse. They now count. The seal is already broken, so the new figures replace the old
ones as a correction and are not a fresh test. The rule, the pass mark and the verdict's conditions stay as they were.
Corrected result: US +9.7c older, +11.4c sealed; worldwide -11.1c and -22.8c; all +4.3c [-2.9, 11.0]. Still failed.
"""

import argparse
from pathlib import Path

import numpy as np

from podium.audit import guard_first_day
from podium.check import choose, load, read_idea, seal_date
from podium.firstday import collect_all, halves, interval, line, list_markets, report, score

SERIES = {"KXNETFLIXRANKSHOWRUNNERUP": "us", "KXNETFLIXRANKMOVIERUNNERUP": "us",
          "KXNETFLIXRANKSHOWGLOBAL2": "global", "KXNETFLIXRANKMOVIEGLOBAL2": "global"}
BAR = 0.9875


def patched() -> None:
    table = load("culture")
    older = table[table["date"] < seal_date(table, "culture")]
    bets = choose(read_idea(Path(__file__).resolve().parents[1] / "ideas" / "culture-favorites.toml"), older)
    bets["period"] = bets["date"].dt.year.astype(str) + np.where(bets["date"].dt.month <= 6, " H1", " H2")
    print("culture favorites, 3 days out, older dates: before costs, then what costs took")
    for period, part in bets.groupby("period"):
        gap = part.assign(profit=part["won"] - part["price"], size=1.0, week=part["group"])
        low, high = interval(gap, 0.95) if part["group"].nunique() > 1 else (np.nan, np.nan)
        print(f"  {period}  {len(part):>4} bets  {100 * gap['profit'].mean():+5.1f}c [{low:+.1f}, {high:+.1f}]  "
              f"spread {100 * (part['ask'] - part['bid']).mean():.1f}c, "
              f"costs {100 * (part['cost'] - part['price']).mean():.1f}c")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", help="downloaded prices, one market per line; missing ones are fetched")
    parser.add_argument("--holdout", action="store_true", help="also open the newest third of the weeks")
    parser.add_argument("--patched", action="store_true", help="only the culture favorites check")
    options = parser.parse_args()
    if options.patched:
        patched()
        raise SystemExit
    markets = list_markets(SERIES)
    have, new = collect_all(markets, Path(options.work))
    if new:
        print("downloaded; run again for the result")
        raise SystemExit
    guard_first_day(markets, have)
    weeks = sorted(markets["week"].unique())
    cut = weeks[len(weeks) * 2 // 3]
    if not options.holdout:
        markets = markets[markets["week"] < cut]
    print(f"{markets['event'].nunique()} events, {markets['week'].nunique()} weeks; sealed from {cut:%Y-%m-%d}")
    report(markets, have, ("us", "global"), BAR, options.holdout, cut)
    print()
    for name, table in zip(("offers", "sell now"), score(markets, have), strict=True):
        print(line(f"{name} everything", table, BAR))
        halves(name, table)
