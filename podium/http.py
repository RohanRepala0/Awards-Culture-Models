"""Polite HTTP: per-host pacing, back-off on 429/5xx, optional on-disk cache."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "podium-research/0.1"
MIN_GAP = {"external-api-read.kalshi.com": 0.2, "en.wikipedia.org": 2.0}
RETRY = {429, 500, 502, 503, 504}

_locks: dict[str, threading.Lock] = {}
_last: dict[str, float] = {}
_guard = threading.Lock()


class FetchError(RuntimeError):
    """A request failed for good."""


def _cache_dir() -> Path:
    return Path(os.environ.get("PODIUM_CACHE", ".cache/podium"))


def _pace(host: str) -> None:
    gap = MIN_GAP.get(host, 0.0)
    if not gap:
        return
    with _guard:
        lock = _locks.setdefault(host, threading.Lock())
    with lock:
        wait = _last.get(host, 0.0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.monotonic()


def _wait(headers, attempt: int) -> float:
    """Return how long to back off after a refusal, always with jitter."""
    grown = random.uniform(0.5, 1.0) * 0.25 * 1.5**attempt
    try:
        return min(float(headers.get("Retry-After")), 30) + grown
    except (TypeError, ValueError):
        pass
    try:
        # Kalshi's reset is the time until the token bucket is full, but a request only needs its own cost.
        cost, left, limit, reset = (
            float(headers.get(f"X-Ratelimit-{name}")) for name in ("Cost", "Remaining", "Limit", "Reset")
        )
        return max(0.0, reset * (cost - left) / (limit - left)) + grown
    except (TypeError, ValueError, ZeroDivisionError):
        return min(2 * grown, 8)


def fetch(url: str, headers: dict | None = None, *, cache: bool = False, tries: int = 12) -> bytes:
    """Return the body of a URL. Set `cache` only for data that can no longer change."""
    path = _cache_dir() / hashlib.sha256(url.encode()).hexdigest()
    if cache and path.exists():
        return path.read_bytes()
    host = urllib.parse.urlsplit(url).netloc
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip", **(headers or {})}
    )
    for attempt in range(tries):
        _pace(host)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code in RETRY and attempt < tries - 1:
                time.sleep(_wait(error.headers, attempt))
                continue
            raise FetchError(f"{error.code} from {host}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt < tries - 1:
                time.sleep(1.0 + attempt)
                continue
            raise FetchError(f"{host} unreachable: {error}") from error
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{threading.get_ident()}.tmp")
        partial.write_bytes(body)
        partial.replace(path)
    return body


def fetch_json(url: str, headers: dict | None = None, *, cache: bool = False):
    """Return a URL's JSON body."""
    return json.loads(fetch(url, headers, cache=cache))
