"""Command line."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import api, tracking
from .audit import (
    audit,
    fetch_number_ones,
    fingerprint,
    reconcile_billboard,
    reconcile_netflix,
    reconcile_oscars,
)
from .backtest import backtest, calibration
from .check import FILES, LOG, IdeaError, check, explain, load, read_idea, read_log, seal_date
from .closing import compare
from .closing import summarize as summarize_closing
from .contests import CEREMONIES, KALSHI_SERIES, KALSHI_SHOWS
from .favorites import STRATEGY, open_shows, report, select
from .models import LogitBettor, MarketBettor
from .oscars_model import accuracy, precursor_walk_forward, versus_market
from .paper import Ledger
from .scan import align, fair_values, hedged_pairs, value_bets
from .sources import SOURCES
from .tape import add_results, load_event, summarize

SHOWS = sorted(
    {show for show, _, _ in KALSHI_SERIES.values()} | {show for show, _ in CEREMONIES} | set(KALSHI_SHOWS.values())
)


def _show(table: pd.DataFrame, empty: str = "Nothing found.") -> None:
    print(empty if table.empty else table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _quotes(args) -> pd.DataFrame:
    if args.quotes:
        return pd.read_csv(args.quotes)
    quotes, notes = api.live_quotes(args.venue, args.show)
    for note in notes:
        print(f"! {note}", file=sys.stderr)
    if quotes.empty:
        sys.exit("No quotes.")
    return quotes


def cmd_quotes(args) -> None:
    quotes = _quotes(args)
    if args.output:
        quotes.to_csv(args.output, index=False)
        print(f"{len(quotes)} quotes on {quotes['contest'].nunique()} contests -> {args.output}")
        return
    table = fair_values(align(quotes))
    table = table[table["fair"].fillna(0) >= 0.02].pivot_table(index=["contest", "key"], columns="venue", values="fair")
    print(table.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-"))


def cmd_scan(args) -> None:
    aligned = align(_quotes(args))
    bets = value_bets(aligned, args.min_edge)
    print("VALUE: cheap against the other venues' consensus, after fees")
    _show(bets.drop(columns="market_id"))
    print("\nHEDGED PAIRS: YES here + NO there under $1 after fees. Read both venues' rules first.")
    _show(hedged_pairs(aligned).drop(columns=["yes_rules", "no_rules", "yes_market", "no_market"]))
    if args.paper:
        placed = Ledger(args.ledger).place(bets, args.bankroll)
        print(f"\n{len(placed)} new paper bets recorded in {args.ledger}.")


def cmd_favorites(args) -> None:
    if args.report:
        for key, value in report(Ledger(args.ledger).read()).items():
            print(f"{key:>18}  {value}")
        return
    shows = open_shows()
    for show, status in shows.items():
        print(f"{show}: {status}")
    ready = [show for show, status in shows.items() if status == "open"]
    if not ready and not args.preview:
        return
    args.show = list(shows) if args.preview else ready
    bets = select(align(_quotes(args)))
    _show(bets.drop(columns="market_id"), "No favorite qualifies.")
    if args.preview:
        print("\nPreview only: nothing recorded. The rule buys when the entry window opens.")
    else:
        placed = Ledger(args.ledger).place(bets, args.bankroll, strategy=STRATEGY)
        print(f"\n{len(placed)} new paper bets recorded in {args.ledger}.")


def cmd_track(args) -> None:
    if args.settle:
        done, waiting = tracking.settle(Ledger(args.ledger))
        print(f"{done} picks settled. Still open after their show: {', '.join(waiting) or 'none'}\n")
        args.report = True
    if args.report:
        _show(tracking.report(Ledger(args.ledger).read()))
        print("\nNo pass mark: a group that does well is an idea for a later test, not a reason to bet.")
        return
    status = tracking.windows()
    for show, state in status.items():
        print(f"{show}: {state}")
    ready = [show for show, state in status.items() if state == "open"]
    if not ready and not args.preview:
        return
    args.show = list(status) if args.preview else ready
    picks, skipped = tracking.pick(align(_quotes(args)))
    _show(picks.drop(columns="market_id"), "No contest has a usable price.")
    print(f"\n{len(skipped)} contests skipped for lack of a usable price: {', '.join(skipped) or 'none'}")
    if args.preview:
        print("Preview only: nothing recorded.")
    else:
        placed = tracking.place(Ledger(args.ledger), picks)
        print(f"{len(placed)} new paper picks recorded in {args.ledger}.")


def cmd_closing(args) -> None:
    ledger = Ledger(args.ledger).read()
    table = compare(ledger[ledger["strategy"] == args.strategy])
    _show(table, "No bets under that strategy.")
    if len(table):
        print(f"\n{summarize_closing(table)}")


def cmd_check(args) -> None:
    try:
        print(explain(check(read_idea(args.idea), args.open_sealed)))
    except IdeaError as error:
        sys.exit(f"Not checked: {error}")


def cmd_audit(args) -> None:
    failed = False
    for name, path in FILES.items():
        table = load(name)
        faults = audit(table, name, seal_date(table, name))
        failed |= bool(faults)
        print(f"{name}: {len(table)} rows, {table['contest'].nunique()} contests, version {fingerprint(path)}: "
              f"{'no faults' if not faults else str(len(faults)) + ' faults'}")
        for fault in faults:
            print(f"  {fault}")
    results = {"Oscar winners against the Oscar results list": reconcile_oscars(load("awards"))}
    if args.charts:
        charts = [pd.read_csv(f"{args.charts}/{n}.tsv", sep="\t", na_values=["N/A"]) for n in ("countries", "global")]
        results["Netflix winners against Netflix's own charts"] = reconcile_netflix(load("culture"), *charts)
    if args.billboard:
        years = range(2023, pd.Timestamp.now().year + 1)
        truth = {kind: {k: v for year in years for k, v in fetch_number_ones(kind, year).items()}
                 for kind in ("song", "album")}
        results["Billboard winners against Wikipedia's lists"] = reconcile_billboard(load("culture"), truth)
    for label, table in results.items():
        print(f"\n{label}")
        for outcome, count in table["outcome"].value_counts().items():
            print(f"  {count:>4}  {outcome}")
        odd = table[table["outcome"].isin(["MISMATCH", "check by hand"])]
        if len(odd):
            _show(odd)
        failed |= (table["outcome"] == "MISMATCH").any()
    if failed:
        sys.exit("\nFix these before trusting a test.")


def cmd_ideas(args) -> None:
    _show(read_log().drop(columns=["fingerprint", "why"]), f"No ideas checked yet. They are recorded in {LOG}.")


def cmd_tape(args) -> None:
    trades = pd.concat([load_event(ticker) for ticker in args.event], ignore_index=True)
    _show(summarize(add_results(trades)))


def cmd_backtest(args) -> None:
    data = api.load_history(args.days)
    bettor = {"logit": LogitBettor, "market": MarketBettor}[args.model](min_edge=args.min_edge)
    result = backtest(bettor, data, half_spread=args.half_spread)
    _show(result.folds)
    print()
    for key, value in result.summary.items():
        shown = f"[{value[0]:.3f}, {value[1]:.3f}]" if isinstance(value, tuple) else (
            f"{value:.3f}" if isinstance(value, float) else value)
        print(f"{key:>18}  {shown}")


def cmd_calibration(args) -> None:
    _show(calibration(api.load_history(args.days)))


def cmd_oscars(args) -> None:
    predicted = precursor_walk_forward(api.load_nominees())
    print("Precursor model, out of sample 2010 onwards")
    _show(accuracy(predicted))
    print(f"\nAgainst the market, {args.days} day(s) out (log loss, lower is better)")
    table = versus_market(predicted, api.load_history(), args.days)
    _show(table)
    print("\nmean", table.drop(columns="contest").mean().round(3).to_dict())


def cmd_ledger(args) -> None:
    ledger = Ledger(args.ledger)
    if args.settle:
        _show(ledger.settle(*args.settle), "No open bets on that contest.")
        return
    table = ledger.read()
    _show(table.drop(columns="market_id"), "The ledger is empty.")
    done = table[table["won"].notna()]
    if len(done):
        staked = (done["cost"] * done["contracts"]).sum()
        print(f"\nsettled {len(done)}, profit {done['profit'].sum():.2f} on {staked:.2f} staked")


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="podium", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument("--venue", action="append", choices=list(SOURCES), help="repeatable; default all")
    live.add_argument("--show", action="append", choices=SHOWS, help="repeatable; default all")
    live.add_argument("--quotes", help="read quotes saved earlier instead of fetching")
    horizon = argparse.ArgumentParser(add_help=False)
    horizon.add_argument("--days", type=int, default=7, choices=(1, 7, 30), help="days before the show")

    sub = commands.add_parser("quotes", parents=[live], help="fair values per venue")
    sub.add_argument("-o", "--output", help="save raw quotes to a CSV")
    sub.set_defaults(run=cmd_quotes)
    sub = commands.add_parser("scan", parents=[live], help="value bets and hedged pairs right now")
    sub.add_argument("--min-edge", type=float, default=0.02)
    sub.add_argument("--paper", action="store_true", help="record the value bets as paper bets")
    sub.add_argument("--bankroll", type=float, default=1000.0)
    sub.add_argument("--ledger", default="paper_ledger.csv")
    sub.set_defaults(run=cmd_scan)
    sub = commands.add_parser("favorites", help="the pre-registered favorites test (paper)")
    sub.add_argument("--preview", action="store_true", help="show what would qualify now; records nothing")
    sub.add_argument("--report", action="store_true", help="score the settled bets")
    sub.add_argument("--bankroll", type=float, default=1000.0)
    sub.add_argument("--ledger", default="paper_ledger.csv")
    sub.set_defaults(run=cmd_favorites, venue=["kalshi", "polymarket"], quotes=None)
    sub = commands.add_parser("track", help="record every contest's favorite, at any price (paper)")
    sub.add_argument("--preview", action="store_true", help="show the favorites now; records nothing")
    sub.add_argument("--report", action="store_true", help="score the settled picks by price group")
    sub.add_argument("--settle", action="store_true", help="settle finished shows from the exchanges, then report")
    sub.add_argument("--ledger", default=tracking.LEDGER)
    sub.set_defaults(run=cmd_track, venue=["kalshi", "polymarket"], quotes=None)
    sub = commands.add_parser("closing", help="compare paper bets with the last price before each show")
    sub.add_argument("--ledger", default="data/favorites_ledger.csv")
    sub.add_argument("--strategy", default=STRATEGY)
    sub.set_defaults(run=cmd_closing)
    sub = commands.add_parser("check", help="test a betting idea on settled awards or culture markets")
    sub.add_argument("idea", help="a TOML file; see ideas/")
    sub.add_argument("--open-sealed", action="store_true", help="read the newest third of the dates, once per rule")
    sub.set_defaults(run=cmd_check)
    sub = commands.add_parser("audit", help="look for faults in the data before trusting a test on it")
    sub.add_argument("--charts", help="folder with Netflix's countries.tsv and global.tsv, to check its winners too")
    sub.add_argument("--billboard", action="store_true", help="also check Billboard winners against Wikipedia")
    sub.set_defaults(run=cmd_audit)
    sub = commands.add_parser("ideas", help="every idea checked so far, and how it did")
    sub.set_defaults(run=cmd_ideas)
    sub = commands.add_parser("tape", help="maker and taker profit on settled Kalshi events")
    sub.add_argument("event", nargs="+", help="event tickers, e.g. KXOSCARDIR-26")
    sub.set_defaults(run=cmd_tape)
    sub = commands.add_parser("backtest", parents=[horizon], help="walk forward over settled contests")
    sub.add_argument("--model", choices=("logit", "market"), default="logit")
    sub.add_argument("--min-edge", type=float, default=0.03)
    sub.add_argument("--half-spread", type=float, default=0.01)
    sub.set_defaults(run=cmd_backtest)
    sub = commands.add_parser("calibration", parents=[horizon], help="price against win rate")
    sub.set_defaults(run=cmd_calibration)
    sub = commands.add_parser("oscars", parents=[horizon], help="precursor model against the market")
    sub.set_defaults(run=cmd_oscars)
    sub = commands.add_parser("ledger", help="show or settle paper bets")
    sub.add_argument("--ledger", default="paper_ledger.csv")
    sub.add_argument("--settle", nargs=2, metavar=("CONTEST", "WINNER"))
    sub.set_defaults(run=cmd_ledger)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
