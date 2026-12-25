import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from podium.history import decision_time
from podium.precursors import matches, parse_winners
from podium.sources import kalshi, novig, polymarket
from podium.sources.base import price

VECTORS = json.loads((Path(__file__).parent / "fixtures/novig_signing_vectors.json").read_text())


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["id"])
def test_novig_signing_vectors(vector):
    given = vector["input"]
    body = (given.get("body") or "").encode()
    built = novig.string_to_sign(given["timestamp"], given["method"], given["path"], given["query"] or "", body)
    assert built == vector["string_to_sign"]


def test_novig_signature_verifies(tmp_path, monkeypatch):
    import base64

    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    pem = tmp_path / "key.pem"
    pem.write_bytes(key.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()))
    monkeypatch.setenv("NOVIG_KEY_ID", "test")
    monkeypatch.setenv("NOVIG_PRIVATE_KEY", str(pem))
    headers = novig.sign_headers("https://api.novig.com/v3/catalog/markets?limit=5&league=NFL")
    message = novig.string_to_sign(headers["Novig-Timestamp"], "GET", "/v3/catalog/markets", "limit=5&league=NFL")
    key.public_key().verify(base64.b64decode(headers["Novig-Signature"]), message.encode())


def test_novig_needs_credentials(monkeypatch):
    monkeypatch.delenv("NOVIG_KEY_ID", raising=False)
    with pytest.raises(novig.NovigCredentialsMissing):
        novig.sign_headers("https://api.novig.com/v3/time")


def test_novig_market():
    market = {
        "marketId": "m", "marketType": "MVP", "league": "NFL", "description": "Brock Purdy MVP",
        "fee": {"preGame": {"coefficient": "0.06"}},
        "outcomes": [{"outcomeId": "n", "name": "No"}, {"outcomeId": "y", "name": "Yes"}],
    }
    book = {"orders": {"y": [{"price": "0.80", "qty": 5000}], "n": [{"price": "0.17", "qty": 20000}]}}
    row = novig.parse_market(market, book, pd.Timestamp("2026-12-25", tz="UTC"))
    assert row["contest"] == "nfl/mvp/2027" and row["candidate"] == "Brock Purdy"
    assert (row["bid"], row["ask"], row["bid_size"], row["ask_size"]) == (0.80, 0.83, 50, 200)
    assert novig.category_of("FINALS_MVP") is None and novig.category_of("SUPER_BOWL_MVP") is None


def test_kalshi_event():
    market = {
        "ticker": "T", "status": "active", "yes_sub_title": "Digger", "yes_bid_dollars": "0.0000",
        "yes_ask_dollars": "1.0000", "rules_primary": "r",
    }
    event = {"event_ticker": "KXCRITICSPIC-27", "mutually_exclusive": True, "markets": [market]}
    row = kalshi.parse_event(event)[0]
    assert math.isnan(row["bid"]) and math.isnan(row["ask"])  # an empty book is not a price of 0 and 1


def test_polymarket_event():
    named = {
        "active": True, "closed": False, "groupItemTitle": "Digger", "conditionId": "c", "bestBid": 0.01,
        "bestAsk": 0.02, "feesEnabled": True, "feeSchedule": {"rate": 0.01},
    }
    rows = polymarket.parse_event("oscars/picture/2027", {"markets": [
        named, {**named, "groupItemTitle": "Film X"}, {**named, "active": False},
    ]})
    assert len(rows) == 1 and rows[0]["fee_rate"] == 0.01
    assert polymarket.settled_winner({"outcomePrices": '["0.5", "0.5"]'}) is None


def test_history_never_looks_ahead():
    moment = datetime(2025, 3, 2, tzinfo=UTC)
    now = int(moment.timestamp())
    assert polymarket.price_before([(now - 3600, 0.4), (now + 1, 0.99)], moment) == 0.4
    assert polymarket.price_before([(now + 1, 0.99)], moment) is None
    assert polymarket.price_before([(now - 30 * 86400, 0.4)], moment) is None  # stale
    assert decision_time("oscars", 2025, 1) == moment
    assert decision_time("oscars", 2025, 7) == datetime(2025, 2, 24, tzinfo=UTC)


def test_price():
    assert price("0.5") == 0.5
    assert all(math.isnan(price(v)) for v in ("0.0000", "1.0000", None, ""))


def test_wikitext_winners():
    text = "\n".join([
        '! rowspan="5" | [[77th Golden Globe Awards|2019]]',
        "| style=\"background:#B0C4DE;\" | '''[[Sam Mendes]]''' || style=\"background:#B0C4DE;\" | "
        "'''''[[1917 (2019 film)|1917]]''''' || rowspan=5|",
        "|-", "| [[Todd Phillips]] || ''[[Joker (2019 film)|Joker]]''",
    ])
    winners = parse_winners(text)
    assert list(winners) == [2019]
    assert matches("Sam Mendes", winners[2019]) and not matches("Todd Phillips", winners[2019])
