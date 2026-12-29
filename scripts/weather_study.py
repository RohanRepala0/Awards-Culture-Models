"""Do free weather forecasts know anything about daily highs and lows that Kalshi's prices do not?

Design fixed on 25 December 2026, before comparing any forecast with a price or result:

- Markets, dates and quotes: the daily high and low temperature events of `routine_study.py`, a day before close. The
  favorites result for them was already known; nothing about forecasts was.
- Forecast: hourly temperatures from five public models (Open-Meteo's archive of past runs), each issued at least 24
  hours before the hour it describes. Take the day's highest or lowest in local standard time and average the models.
- Correction: subtract the mean error, and use the spread of errors (at least 1F), for that city over the 45 days ending
  two days before. At least 20 days are needed. Observed values are the National Weather Service climate reports.
- Chance of each bracket: a normal curve, then averaged half and half with the market's mid price.
- Bet: per event, the one side with the best expected profit after the ask and taker fee, if that is at least 3c and the
  spread is at most 10c.
- Main test: mean profit held to settlement, early dates first, later third sealed; whole dates resampled.
- Pass: positive in both sets, with a 95% interval over all dates above zero.
- More sensitive side check: squared error of the half-and-half chance minus that of the mid price. Below zero means the
  forecast adds something, even if costs swallow it.

Early dates, recorded before the later ones were opened: 654 bets on 24 dates, -3.56c a contract [-5.56, -1.20], when
the rule expected +11.3c. Squared error was worse than the mid price: half and half +0.0064, forecast alone +0.0244.
"""

import argparse
import re
from datetime import timedelta

import numpy as np
import pandas as pd
from routine_study import add_quotes, line, list_markets, patiently
from scipy.stats import norm

from podium.audit import guard
from podium.fees import KALSHI_RATE, all_in
from podium.sources.kalshi import API

MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless", "jma_seamless"]
STANDARD_OFFSET = {  # hours from UTC, never daylight time: climate days ignore it
    "KNYC": -5, "KPHL": -5, "KATL": -5, "KBOS": -5, "KDCA": -5, "KMIA": -5, "KAUS": -6, "KMDW": -6, "KDFW": -6,
    "KHOU": -6, "KMSP": -6, "KMSY": -6, "KOKC": -6, "KSAT": -6, "KDEN": -7, "KPHX": -7, "KLAX": -8, "KLAS": -8,
    "KSEA": -8, "KSFO": -8,
}
START, END = "2026-09-10", "2026-12-24"


def station_errors(station: str) -> dict[str, pd.DataFrame]:
    """Return daily forecast and observed highs and lows for one station."""
    report = patiently(f"https://mesonet.agron.iastate.edu/json/cli.py?station={station}&year=2026")["results"]
    seen = pd.DataFrame(report).set_index("valid")
    place = patiently(f"https://api.weather.gov/stations/{station}")["geometry"]["coordinates"]
    hourly = patiently(
        f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={place[1]:.3f}&longitude={place[0]:.3f}"
        f"&hourly=temperature_2m_previous_day1&models={','.join(MODELS)}&start_date={START}&end_date=2026-12-25"
        "&temperature_unit=fahrenheit")["hourly"]
    table = pd.DataFrame(hourly)
    local = pd.to_datetime(table.pop("time")) + timedelta(hours=STANDARD_OFFSET[station])
    table = table.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    out = {}
    for kind in ("high", "low"):
        days = table.groupby(local.dt.strftime("%Y-%m-%d"))
        whole = days.count().eq(24)
        daily = (days.max() if kind == "high" else days.min()).where(whole)
        frame = pd.DataFrame({"forecast": daily.mean(axis=1), "models": daily.notna().sum(axis=1)})
        frame["observed"] = pd.to_numeric(seen[kind], errors="coerce").reindex(frame.index)
        out[kind] = frame[(frame.index >= START) & (frame.index <= END)]
    return out


def outlook(frame: pd.DataFrame, day: str) -> tuple[float, float] | None:
    """Return the corrected mean and spread for a day, using only reports out by then."""
    if day not in frame.index or not np.isfinite(frame.at[day, "forecast"]):
        return None
    last = str((pd.Timestamp(day) - timedelta(days=2)).date())
    first = str((pd.Timestamp(day) - timedelta(days=46)).date())
    errors = (frame["observed"] - frame["forecast"]).loc[first:last].dropna()
    if len(errors) < 20:
        return None
    return frame.at[day, "forecast"] + errors.mean(), max(1.0, errors.std())


def brackets(series: list[str]) -> pd.DataFrame:
    """Return each market's station, day and inclusive temperature range."""
    rows = []
    for name in series:
        cursor = ""
        for _ in range(6):
            page = patiently(f"{API}/markets?series_ticker={name}&status=settled&limit=1000{cursor}")
            for m in page["markets"]:
                code = re.search(r"\(CLI([A-Z]{3})\)", m["rules_primary"])
                day = re.search(r" for ([A-Z][a-z]{2} \d{1,2}, \d{4})", m["rules_primary"])
                if not code or not day:
                    continue
                low, high = m.get("floor_strike"), m.get("cap_strike")
                kind = m["strike_type"]
                rows.append({
                    "ticker": m["ticker"], "station": "K" + code.group(1),
                    "day": str(pd.Timestamp(day.group(1)).date()),
                    "kind": "low" if name.startswith("KXLOWT") else "high",
                    "from": -np.inf if kind == "less" else low + 1 if kind == "greater" else low,
                    "to": np.inf if kind == "greater" else high - 1 if kind == "less" else high,
                    "settled_at": pd.to_numeric(m.get("expiration_value"), errors="coerce"),
                })
            if not page.get("cursor"):
                break
            cursor = f"&cursor={page['cursor']}"
    return pd.DataFrame(rows).drop_duplicates("ticker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="also open the latest third of the dates")
    holdout = parser.parse_args().holdout
    markets = list_markets()
    dates = sorted(markets["date"].unique())
    cut = dates[len(dates) * 2 // 3]
    markets = markets[markets["series"].str.match(r"KX(HIGH|LOWT)")]
    markets = markets.merge(brackets(sorted(markets["series"].unique())), on="ticker")
    if not holdout:
        markets = markets[markets["date"] < cut]
    errors = {station: station_errors(station) for station in sorted(markets["station"].unique())}
    views = {key: outlook(errors[key[0]][key[1]], key[2])
             for key in markets[["station", "kind", "day"]].drop_duplicates().itertuples(index=False, name=None)}
    markets["view"] = [views[key] for key in zip(markets["station"], markets["kind"], markets["day"], strict=True)]
    print(f"{markets['event'].nunique()} events, {markets['view'].isna().groupby(markets['event']).any().sum()} "
          "without a forecast")
    observed = [errors[s][k]["observed"].get(d, np.nan)
                for s, k, d in zip(markets["station"], markets["kind"], markets["day"], strict=True)]
    same = pd.Series(observed, index=markets.index) == markets["settled_at"]
    print(f"climate report equals the settled value: {100 * same.mean():.0f}%")
    # Ask for quotes with every market in the hour, as routine_study does, so its downloads are reused.
    everything = list_markets()
    quoted = add_quotes(everything if holdout else everything[everything["date"] < cut])[["ticker", "bid", "ask"]]
    table = markets[markets["view"].notna()].merge(quoted, on="ticker")
    guard(table, ["ticker"], [("bid", "ask")], "yes_won", "event")
    mean, spread = np.array(table["view"].tolist()).T
    table["model"] = norm.cdf((table["to"] + 0.5 - mean) / spread) - norm.cdf((table["from"] - 0.5 - mean) / spread)
    table["mid"] = (table["bid"] + table["ask"]) / 2
    table["blend"] = (table["model"] + table["mid"]) / 2
    result = table["yes_won"].astype(float)
    sides = pd.concat([
        table.assign(price=table["ask"], chance=table["blend"], won=result),
        table.assign(price=1 - table["bid"], chance=1 - table["blend"], won=1 - result)], ignore_index=True)
    sides = sides[(sides["ask"] - sides["bid"] <= 0.10 + 1e-9) & sides["price"].between(0.01, 0.99)].copy()
    sides["cost"] = [all_in(price, KALSHI_RATE) for price in sides["price"]]
    sides["expected"] = sides["chance"] - sides["cost"]
    bets = sides[sides["expected"] >= 0.03].sort_values(["event", "expected", "ticker"], ascending=[True, False, True])
    bets = bets.drop_duplicates("event").copy()
    bets["profit"] = bets["won"] - bets["cost"]
    for name in ("model", "blend"):
        table[name + "_gain"] = (table[name] - result) ** 2 - (table["mid"] - result) ** 2
    for name, keep in (("early", lambda t: t["date"] < cut), ("late", lambda t: t["date"] >= cut),
                       ("all", lambda t: t["date"] == t["date"])):
        if not holdout and name != "early":
            continue
        part, bet = table[keep(table)], bets[keep(bets)]
        print(line(f"MAIN {name}", bet))
        for kind, group in bet.groupby("kind"):
            print(line(f"  {kind} temperature", group))
        priced = (part["mid"] - part["yes_won"]) ** 2
        print(f"  squared error of the mid price: {priced.mean():.4f}; "
              f"expected profit {100 * bet['expected'].mean():.1f}c")
        for column in ("model_gain", "blend_gain"):
            days = part.groupby("date")[column].agg(["sum", "size"]).to_numpy()
            draws = days[np.random.default_rng(0).integers(0, len(days), (10000, len(days)))].sum(axis=1)
            low, high = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
            print(f"  {column.split('_')[0]} minus mid: {part[column].mean():+.5f} [{low:+.5f}, {high:+.5f}]")
