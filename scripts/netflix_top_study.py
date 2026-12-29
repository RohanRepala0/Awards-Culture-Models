"""Does the first-day rule also make money on the US "#1 on Netflix" markets?

The rule was chosen by someone else on the "#2 on Netflix" markets and made +10.2c a contract there [3.5, 16.4], on
weeks that were partly used to choose it. The #1 markets settle on the same chart, but the rule has not been scored on
them here, and its author reports it for #2 only. The author may have tried #1 privately; we cannot know. Design fixed
on 29 December 2026, before scoring any offer on these markets:

- Already seen: these markets' first-day prices were used in `netflix_model_study.py`, which compared a chart model
  with the market. It bought far more YES than NO, and those bets came out about even. Nobody here has looked at
  selling.
- Markets: the weekly US #1 show and #1 movie events, titles listed within an hour of the event's first market, one
  winner at most. Unlisted winners count as a loss for every listed title.
- MAIN: the rule unchanged (`podium/firstday.py`), resting offers, first 24 hours, replayed from public trades.
  Selling at once at the bid is reported as a check that needs no resting order.
- Profit per contract; intervals resample whole chart weeks. The eighth idea on culture markets, so the range is
  99.38%.
- Sealed: the newest third of the weeks, opened with `--holdout` after the older result is recorded.
- Pass: money made on older and on sealed weeks, and the range over all weeks above zero.
- What it can show: 102 weeks should reveal about 5c to 6c a contract, going by how much the #2 weeks varied.
- A pass is a reason to add these markets to the paper test, not to bet. The same chart decides #1 and #2, so the two
  are not independent, and a replay cannot show whether our own offers would have been reached first.

Result: failed on the older weeks (before 4 May 2026), -3.4c a contract [-11.6, 4.5] on 66 weeks, shows and movies
alike. Selling at once +0.2c [-12.9, 13.4]. It cannot pass any more, so the sealed weeks stay closed.
"""

import argparse
from pathlib import Path

from podium.audit import guard_first_day
from podium.firstday import collect_all, halves, line, list_markets, report, score

SERIES = {"KXNETFLIXRANKSHOW": "show", "KXNETFLIXRANKMOVIE": "movie"}
BAR = 1 - 0.05 / 8


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, help="downloaded prices; missing ones are fetched")
    parser.add_argument("--holdout", action="store_true", help="also open the newest third of the weeks")
    options = parser.parse_args()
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
    for name, table in zip(("offers", "sell now"), score(markets, have), strict=True):
        print()
        print(line(f"MAIN {name} older", table[table["week"] < cut], BAR))
        if options.holdout:
            print(line(f"MAIN {name} sealed", table[table["week"] >= cut], BAR))
            print(line(f"MAIN {name} all", table, BAR))
            halves(name, table)
    print("\nby kind, 95% ranges")
    report(markets, have, ("show", "movie"), 0.95, options.holdout, cut)
