"""Novig v3 catalog. Sports only: MVP, rookie and similar futures, no film or music awards.

Every request, reads included, must be signed (Ed25519). Create a read-only `trading::read` key in your Novig
profile and set:

    NOVIG_KEY_ID        the key's UUID
    NOVIG_PRIVATE_KEY   path to the PEM private key
    NOVIG_HOST          optional; defaults to production. Paper: https://api.paper.novig.com

The key is read from disk when a request is signed, and is never stored on the object or printed.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote_to_bytes, urlsplit

import pandas as pd

from ..contests import contest_id, is_placeholder
from ..http import fetch_json
from .base import MarketSource, price

HOST = "https://api.novig.com"
LEAGUES = {"NFL": "nfl", "NBA": "nba"}
# Suffix of a market type -> category. Types are discovered from the API, then matched against these.
CATEGORIES = [
    (r"OFFENSIVE_ROOKIE", "offensive-rookie"),
    (r"DEFENSIVE_ROOKIE", "defensive-rookie"),
    (r"OFFENSIVE_PLAYER_OF_THE_YEAR", "offensive-player"),
    (r"DEFENSIVE_PLAYER_OF_THE_YEAR", "defensive-player"),
    (r"COMEBACK_PLAYER", "comeback-player"),
    (r"COACH_OF_THE_YEAR", "coach"),
    (r"ROOKIE_OF_THE_YEAR", "rookie"),
    (r"^((NFL|NBA|LEAGUE|REGULAR_SEASON|SEASON)_)?MVP$", "mvp"),
]


class NovigCredentialsMissing(RuntimeError):
    """The Novig key is not configured."""


def canonical_query(raw: str) -> str:
    """Return the canonical form of a raw query string."""
    pairs = []
    for part in raw.split("&"):
        if part:
            name, _, value = part.partition("=")
            pairs.append(tuple(quote(unquote_to_bytes(x), safe="-._~") for x in (name, value)))
    return "&".join(f"{n}={v}" for n, v in sorted(pairs))


def string_to_sign(millis: int | str, method: str, path: str, query: str, body: bytes = b"") -> str:
    """Return the six-line NOVIG-V3 string."""
    digest = hashlib.sha256(body).hexdigest()
    return "\n".join(["NOVIG-V3", str(millis), method.upper(), path, canonical_query(query), digest])


def sign_headers(url: str, method: str = "GET", body: bytes = b"") -> dict[str, str]:
    """Return the three signature headers of a request."""
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    key_id, key_path = os.environ.get("NOVIG_KEY_ID"), os.environ.get("NOVIG_PRIVATE_KEY")
    if not key_id or not key_path:
        raise NovigCredentialsMissing("Set NOVIG_KEY_ID and NOVIG_PRIVATE_KEY to read Novig.")
    millis = str(int(time.time() * 1000))
    parts = urlsplit(url)
    message = string_to_sign(millis, method, parts.path, parts.query, body)
    signature = load_pem_private_key(Path(key_path).read_bytes(), password=None).sign(message.encode())
    return {
        "Novig-Key-Id": key_id,
        "Novig-Timestamp": millis,
        "Novig-Signature": base64.b64encode(signature).decode(),
    }


def category_of(market_type: str) -> str | None:
    """Return the award category of a Novig market type, or `None`."""
    return next((category for pattern, category in CATEGORIES if re.search(pattern, market_type)), None)


def award_year(league: str, now: pd.Timestamp) -> int:
    """Return the year the award of the season in progress is handed out.

    NFL awards come in February and NBA awards by June, so from July on it is next year's award.
    """
    cutoff = 3 if league == "NFL" else 7
    return now.year + (now.month >= cutoff)


def candidate_of(description: str, market_type: str) -> str:
    """Return the player a futures market is about, given e.g. 'Nikola Jokic Finals MVP'."""
    text = re.sub(re.escape(market_type), "", description, flags=re.I)
    words = r"\s+(nfl|nba|league|regular season|offensive|defensive|comeback|rookie|coach|player|mvp)\b.*$"
    return re.sub(words, "", text, flags=re.I).strip(" -–—")


def parse_market(market: dict, book: dict, now: pd.Timestamp) -> dict | None:
    """Return the quote row of one YES/NO futures market and its order book."""
    category = category_of(market["marketType"])
    league = market.get("league")
    if category is None or league not in LEAGUES:
        return None
    # Outcomes have no fixed order, so sides are found by name.
    sides = {o["name"].lower(): o["outcomeId"] for o in market["outcomes"]}
    name = candidate_of(market["description"], market["marketType"])
    if set(sides) != {"yes", "no"} or is_placeholder(name):
        return None
    # Every resting order is a bid, best first; buying YES means taking the other side of a NO bid.
    yes, no = (book["orders"].get(sides[side]) or [] for side in ("yes", "no"))
    rate = (market.get("fee") or {}).get("preGame") or {}
    return {
        "venue": "novig",
        "contest": contest_id(LEAGUES[league], category, award_year(league, now)),
        "candidate": name,
        "market_id": market["marketId"],
        "bid": price(yes[0]["price"]) if yes else float("nan"),
        "ask": price(round(1 - float(no[0]["price"]), 6)) if no else float("nan"),
        # Novig contracts pay 1 cent; sizes are converted to $1 contracts to match the other venues.
        "bid_size": yes[0]["qty"] / 100 if yes else 0.0,
        "ask_size": no[0]["qty"] / 100 if no else 0.0,
        "fee_rate": float(rate.get("coefficient") or 0.0),
        "volume": float("nan"),
        "rules": market["description"],
    }


class Novig(MarketSource):
    """Live quotes for season award futures."""

    name = "novig"

    def __init__(self) -> None:
        self.host = os.environ.get("NOVIG_HOST", HOST).rstrip("/")

    def _get(self, path: str):
        url = f"{self.host}{path}"
        return fetch_json(url, sign_headers(url), tries=2)  # a signature is only valid for 30 seconds

    def quotes(self, shows: list[str] | None = None) -> pd.DataFrame:
        now, rows = pd.Timestamp.now(tz="UTC"), []
        for league, show in LEAGUES.items():
            if shows and show not in shows:
                continue
            after = ""
            while True:
                page = self._get(f"/v3/catalog/markets?league={league}&limit=5000{after}")
                for market in page["items"]:
                    if market.get("status") != "OPEN" or category_of(market["marketType"]) is None:
                        continue
                    book = self._get(f"/v3/catalog/markets/{market['marketId']}/book?depth=1")
                    row = parse_market({**market, "league": league}, book, now)
                    if row:
                        rows.append(row)
                if not page.get("next"):
                    break
                after = f"&after={quote(page['next'], safe='')}"
        return self.frame(rows)
