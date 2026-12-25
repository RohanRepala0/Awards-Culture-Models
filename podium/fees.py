"""Taker fees. All three venues charge `rate * p * (1 - p)` per $1 contract; only the rate differs."""

KALSHI_RATE = 0.07  # multiplied by the series' fee_multiplier


def taker_fee(price: float, rate: float) -> float:
    """Return the fee, in dollars, on one contract that pays $1."""
    return rate * price * (1.0 - price)


def all_in(price: float, rate: float) -> float:
    """Return what one $1 contract really costs a taker."""
    return price + taker_fee(price, rate)
