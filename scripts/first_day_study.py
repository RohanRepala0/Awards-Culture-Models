"""Does the first-day gap on US Netflix markets also show up on Billboard and Spotify's weekly charts?

Selling YES on opening day made about +8c a contract on the US "#2 on Netflix" markets, but those weeks had already been
used to choose the rule. These markets were not. Design fixed on 25 December 2026, before downloading any price for it:

- Markets: "billboard" is the weekly #1 song, #2 song and #1 album; "spotify" is the weekly US top song. Top 10 markets
  are left out because several titles win. Titles listed within an hour of the event's first market; events with exactly
  one winner; the first 24 hours only.
- MAIN: the Netflix rule, unchanged (`podium/firstday.py`). Offer to sell YES at 0.65 x mid + 10c, filled only when a
  buyer pays more, 5 contracts a trade, 25 a title, hold to settlement. Taker check: sell at once at the bid.
- Profit per contract; intervals resample whole chart weeks. Songs repeat from week to week, so weeks are not fully
  independent and the ranges are a little too narrow.
- Billboard and Spotify are judged apart. They are the fifth and sixth ideas on culture markets, so each needs a 99.17%
  range, not 95%.
- Sealed: the newest third of each group's weeks, opened with `--holdout` after the older result is recorded.
- Pass, for a group: money made on older and on sealed weeks, and its range over all weeks above zero.
- What it can show: Netflix weeks varied enough that 55 of them reveal about 10c at this bar; Billboard has about 180.
- Side check, a lead at most: is the profit larger in events with more buyers than the group's median? That is the guess
  that casual buyers cause the gap. The count is known only afterwards, so it is not a trading rule.

Older weeks, recorded before the rest were opened. Billboard (before 27 October 2025): offers -4.0c a contract
[-19.6, 11.0] on 54 weeks, selling at once -0.8c on 41 sales; it has already failed. Spotify (before 19 January 2026):
offers filled in fewer than 5 weeks, too few to say anything; selling at once +0.3c on 11 sales.

Result: Billboard failed, sealed -17.2c [-33.1, -1.1], all -9.9c [-21.4, 1.5]. Spotify could not be judged: 136
contracts in 12 weeks, +3.5c [-26.1, 27.3]. The busy-event check says nothing, as almost every fill was in a busy event.

Correction, 29 December 2026, written before reading any result it changes. An independent review found that asking for
exactly one winner dropped events won by a title Kalshi had not listed. Every listed title lost there, so leaving
them out made selling look worse. They now count. The seal is already broken, so the new figures replace the old
ones as a correction and are not a fresh test. The rule, the pass mark and the verdict's conditions stay as they were.
Corrected result: Billboard -3.8c older, -16.8c sealed, all -9.6c [-20.8, 1.6]. Still failed; Spotify still too few.
"""

import argparse
from pathlib import Path

from podium.audit import guard_first_day
from podium.firstday import collect_all, halves, line, list_markets, report, score

SERIES = {"KXTOPSONG": "billboard", "KXTOPALBUM": "billboard", "KXBILLBOARDRUNNERUPSONG": "billboard",
          "KXSPOTIFYW": "spotify"}
BAR = 1 - 0.05 / 6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, help="downloaded prices; missing ones are fetched")
    parser.add_argument("--holdout", action="store_true", help="also open the newest third of each group's weeks")
    options = parser.parse_args()
    markets = list_markets(SERIES)
    have, new = collect_all(markets, Path(options.work))
    if new:
        print("downloaded; run again for the result")
        raise SystemExit
    guard_first_day(markets, have)
    for area, part in markets.groupby("area"):
        weeks = sorted(part["week"].unique())
        cut = weeks[len(weeks) * 2 // 3]
        if not options.holdout:
            part = part[part["week"] < cut]
        print(f"\n{area}: {part['event'].nunique()} events, {part['week'].nunique()} weeks; sealed from {cut:%Y-%m-%d}")
        report(part, have, (area,), BAR, options.holdout, cut)
        offers, sales = score(part, have)
        print()
        print(line(f"offers {area} all", offers, BAR))
        print(line(f"sell now {area} all", sales, BAR))
        halves("offers", offers)
        buys = offers.groupby("event")["buys"].transform("sum")
        middle = offers.assign(total=buys).drop_duplicates("event")["total"].median()
        print(line("  busier events", offers[buys > middle], 0.95))
        print(line("  quieter events", offers[buys <= middle], 0.95))
        for name, group in offers.groupby(offers["ticker"].str.split("-").str[0]):
            print(line(f"  {name.removeprefix('KX')}", group, 0.95))
