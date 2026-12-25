"""Data sources."""

from .kalshi import Kalshi
from .novig import Novig, NovigCredentialsMissing
from .polymarket import Polymarket

SOURCES = {"kalshi": Kalshi, "polymarket": Polymarket, "novig": Novig}

__all__ = ["SOURCES", "Kalshi", "Novig", "NovigCredentialsMissing", "Polymarket"]
