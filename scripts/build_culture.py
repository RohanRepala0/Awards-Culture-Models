"""Build data/culture.csv: what Kalshi's settled culture markets cost 1, 3 and 7 days before they closed, and who won.

Charts, streaming ranks, album sales and review scores, back to 2023. Rules for what goes in, fixed before any result:

- Only series that close on a schedule: at least 80% of events, and the event itself, must close on the hour, half hour
  or a minute to the hour. Markets that close whenever the answer arrives would leak it through the decision time, so
  reality-show eliminations, YouTube views and search rankings are left out.
- An event's close is its latest market's close. The quote is the last hourly bid and ask at or before each moment.
- Archived prices come one market at a time, so events are read in a fixed random order (a hash of the ticker). Stopping
  early leaves a fair sample. Progress is saved in --work, and running again carries on from there.
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from podium.fees import KALSHI_RATE
from podium.http import FetchError, fetch_json
from podium.sources.kalshi import API

SERIES = {
    "KXTOPSONG": "billboard", "KXTOPALBUM": "billboard", "KXRANKLISTSONGTOP10": "billboard", "KXSPOTIFYW": "spotify",
    "KXTOPMONTHLY": "spotify", "KXNETFLIXRANKMOVIE": "netflix", "KXNETFLIXRANKSHOW": "netflix",
    "KXNETFLIXRANKMOVIEGLOBAL": "netflix", "KXNETFLIXRANKSHOWGLOBAL": "netflix", "KXRT": "reviews", "KXMC": "reviews",
    "KXALBUMSALES": "album-sales", "KXALBUMEQUIV": "album-sales", "KXPUREALBUMS": "album-sales",
}
DAYS = (1, 3, 7)
OUT = Path(__file__).resolve().parents[1] / "data" / "culture.csv"


def patiently(url: str, cache: bool = False) -> dict:
    for _ in range(20):
        try:
            return fetch_json(url, cache=cache)
        except FetchError as error:
            if str(error).startswith("404"):
                return {}
            time.sleep(3)
    raise FetchError(f"gave up on {url[:80]}")


def list_markets() -> pd.DataFrame:
    """Return every settled yes/no market of the scheduled series, with its event's close."""
    rows = []
    for series in SERIES:
        for path in ("historical/markets?", "markets?status=settled&"):
            cursor = ""
            while True:
                page = patiently(f"{API}/{path}series_ticker={series}&limit=1000{cursor}", cache=True)
                rows += [{"series": series, "event": m["event_ticker"], "ticker": m["ticker"],
                          "candidate": m["yes_sub_title"], "opened": m["open_time"], "closed": m["close_time"],
                          "archived": path.startswith("hist"), "result": m["result"]} for m in page["markets"]]
                if not page.get("cursor"):
                    break
                cursor = f"&cursor={page['cursor']}"
    table = pd.DataFrame(rows).drop_duplicates("ticker")
    for column in ("opened", "closed"):
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601")
    table["close"] = table.groupby("event")["closed"].transform("max")
    on_time = table["close"].dt.minute.isin([0, 30, 59]) & (table["close"].dt.second == 0)
    events = table.assign(on_time=on_time).drop_duplicates("event")
    regular = events.groupby("series")["on_time"].mean() >= 0.8
    print("dropped for irregular closes:", ", ".join(regular.index[~regular]) or "none", flush=True)
    return table[on_time & table["series"].map(regular)]


def quote(candles: list[dict], suffix: str, moment: float) -> tuple[float, float] | None:
    past = [c for c in candles if c["end_period_ts"] <= moment]
    if not past or past[-1]["yes_bid"][f"close{suffix}"] is None or past[-1]["yes_ask"][f"close{suffix}"] is None:
        return None
    return tuple(float(past[-1][side][f"close{suffix}"]) for side in ("yes_bid", "yes_ask"))


def read_event(event: str, markets: pd.DataFrame) -> list[dict]:
    """Return one row per market and horizon at which the market was open and quoted."""
    close = markets["close"].iloc[0]
    end = int(close.timestamp())
    window = f"start_ts={end - 9 * 86400}&end_ts={end - 86400}&period_interval=60"
    moments = {days: end - days * 86400 for days in DAYS}
    # Kalshi sometimes lists one title twice. Both are real markets, so the later ticker is named apart.
    again = markets.sort_values("ticker").groupby("candidate").cumcount()
    markets = markets.assign(candidate=markets["candidate"] + again.map(lambda n: f" ({n + 1})" if n else ""))
    markets = markets[(markets["opened"].map(pd.Timestamp.timestamp) <= moments[1]) & (markets["result"] != "")]
    candles = {}
    live = markets.loc[~markets["archived"], "ticker"].tolist()
    for i in range(0, len(live), 50):
        page = patiently(f"{API}/markets/candlesticks?market_tickers={','.join(live[i:i + 50])}&{window}")
        candles |= {m["market_ticker"]: (m["candlesticks"], "_dollars") for m in page["markets"]}
    for ticker in markets.loc[markets["archived"], "ticker"]:
        page = patiently(f"{API}/historical/markets/{ticker}/candlesticks?{window}")
        candles[ticker] = (page.get("candlesticks", []), "")
    rows = []
    for m in markets.itertuples():
        # A market can close before its event does. After that there is nothing to buy.
        for days, moment in moments.items():
            if m.result not in ("yes", "no") or not m.opened.timestamp() <= moment < m.closed.timestamp():
                continue
            found = quote(*candles.get(m.ticker, ([], "")), moment)
            if found:
                rows.append({"date": str(close.date()), "contest": event, "show": SERIES[m.series], "series": m.series,
                             "candidate": m.candidate, "days_before": days, "bid": found[0], "ask": found[1],
                             "fee_rate": KALSHI_RATE, "won": int(m.result == "yes")})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, help="progress file, one event per line")
    parser.add_argument("--minutes", type=float, default=100, help="stop starting new events after this long")
    options = parser.parse_args()
    work, stop = Path(options.work), time.monotonic() + 60 * options.minutes
    done = {json.loads(line)["event"]: json.loads(line)["rows"] for line in work.open()} if work.exists() else {}
    events = {event: part for event, part in list_markets().groupby("event")}
    order = sorted(events, key=lambda e: hashlib.sha256(e.encode()).hexdigest())
    waiting = [e for e in order if e not in done]
    print(f"{len(order)} events, {sum(map(len, events.values()))} markets, {len(waiting)} events to read", flush=True)

    def job(event: str):
        return (event, read_event(event, events[event])) if time.monotonic() < stop else None

    with ThreadPoolExecutor(3) as pool, work.open("a") as file:
        for result in pool.map(job, waiting):
            if result:
                done[result[0]] = result[1]
                file.write(json.dumps({"event": result[0], "rows": result[1]}) + "\n")
                file.flush()
    table = pd.DataFrame([row for event in order for row in done.get(event, [])])
    table = table.sort_values(["date", "contest", "candidate", "days_before"])
    table.to_csv(OUT, index=False)
    print(f"{len(done)} of {len(order)} events read; {len(table)} rows on {table['contest'].nunique()} events -> {OUT}")
