"""Name every contest the same way on every venue.

A contest is identified by `show/category/year`, where `year` is the calendar year the award is handed out.
Kalshi and Polymarket each label years their own way (season, ceremony number, stale slugs), so the mapping
is explicit. A contest that cannot be mapped is dropped rather than guessed.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

# --- Ceremony dates (local date of the show). Only shows with one fixed night are used in backtests. ---
CEREMONIES: dict[tuple[str, int], date] = {
    ("oscars", 2024): date(2024, 3, 10),
    ("oscars", 2025): date(2025, 3, 2),
    ("oscars", 2026): date(2026, 3, 15),
    ("golden-globes", 2025): date(2025, 1, 5),
    ("golden-globes", 2026): date(2026, 1, 11),
    ("critics-choice", 2025): date(2025, 2, 7),
    ("critics-choice", 2026): date(2026, 1, 4),
    ("sag", 2025): date(2025, 2, 23),
    ("bafta", 2025): date(2025, 2, 16),
    ("grammys", 2025): date(2025, 2, 2),
    ("grammys", 2026): date(2026, 2, 1),
    ("emmys", 2024): date(2024, 9, 15),
    ("emmys", 2025): date(2025, 9, 14),
    ("nfl", 2025): date(2025, 2, 6),
    ("nfl", 2026): date(2026, 2, 5),
    ("heisman", 2024): date(2024, 12, 14),
    ("heisman", 2025): date(2025, 12, 13),
    ("nfl-draft", 2024): date(2024, 4, 25),
    ("nfl-draft", 2025): date(2025, 4, 24),
    ("nfl-draft", 2026): date(2026, 4, 23),
    ("nba-draft", 2024): date(2024, 6, 26),
    ("nba-draft", 2025): date(2025, 6, 25),
}

# Shows still to come, from the venues' own contract rules. Kept apart: these have no results yet.
UPCOMING: dict[tuple[str, int], date] = {
    ("critics-choice", 2027): date(2027, 1, 3),
    ("golden-globes", 2027): date(2027, 1, 10),
    ("oscars", 2027): date(2027, 3, 14),
}

SHOWS = [
    ("oscars", r"oscars?\b"),
    ("golden-globes", r"golden globes?\b"),
    ("critics-choice", r"critics'? choice( awards?)?"),
    ("sag", r"(the )?actor awards?\b|sag awards?\b"),
    ("bafta", r"baftas?( film)?( awards?)?"),
    ("grammys", r"grammys?\b"),
    ("emmys", r"emmys?\b"),
]
SPORTS = [
    ("nfl-draft", r"(nfl|pro football) draft.*?(\d+)(st|nd|rd|th) (overall )?pick", "pick-{}"),
    ("nba-draft", r"nba draft.*?(\d+)(st|nd|rd|th) (overall )?pick", "pick-{}"),
    ("nfl", r"(?:nfl|pro football).*?\b(mvp)\b", "mvp"),
    ("nfl", r"(?:nfl|pro football).*?(offensive|defensive) (rookie|player) of the year", "{}-{}"),
    ("nfl", r"(?:nfl|pro football).*?(coach|comeback player) of the year", "{}"),
    ("nba", r"^nba:?( 20\d\d-\d\d)? (mvp)\b", "mvp"),
    ("nba", r"^nba:?.*?(rookie|coach|defensive player|clutch player|sixth man) of the year", "{}"),
    ("nba", r"^nba:?.*?(most improved player)", "{}"),
    ("heisman", r"^heisman( trophy)? winner", "winner"),
]
REJECT = re.compile(
    r"nomin|^will |will win|how many|most |attend|said|scenario|top \d|lottery|super bowl|finals|playoff|all-star|"
    r"rising stars|all-nba|all-rookie|all-defensive|delay|perform at|host"
)
MOST_OK = re.compile(r"most improved player")

# Kalshi series -> (show, category, kind of year suffix). "award" means the suffix is already the award year.
_K = "award"
KALSHI_SERIES: dict[str, tuple[str, str, str]] = {
    "KXOSCARPIC": ("oscars", "picture", _K),
    "KXOSCARDIR": ("oscars", "director", _K),
    "KXOSCARACTO": ("oscars", "actor", _K),
    "KXOSCARACTR": ("oscars", "actress", _K),
    "KXOSCARSUPACTO": ("oscars", "supporting actor", _K),
    "KXOSCARSUPACTR": ("oscars", "supporting actress", _K),
    "KXOSCARSPLAY": ("oscars", "original screenplay", _K),
    "KXOSCARASPLAY": ("oscars", "adapted screenplay", _K),
    "KXOSCARANIMATED": ("oscars", "animated feature", _K),
    "KXOSCARINTLFILM": ("oscars", "international feature", _K),
    "KXOSCARDOCU": ("oscars", "documentary feature", _K),
    "KXOSCARCINE": ("oscars", "cinematography", _K),
    "KXOSCARSCORE": ("oscars", "original score", _K),
    "KXOSCARSONG": ("oscars", "original song", _K),
    "KXOSCAREDIT": ("oscars", "film editing", _K),
    "KXOSCARPROD": ("oscars", "production design", _K),
    "KXOSCARCOSTUME": ("oscars", "costume design", _K),
    "KXOSCARSOUND": ("oscars", "sound", _K),
    "KXOSCARMAH": ("oscars", "makeup and hairstyling", _K),
    "KXCRITICSPIC": ("critics-choice", "picture", _K),
    "KXCRITICSDIR": ("critics-choice", "director", _K),
    "KXCRITICSACTO": ("critics-choice", "actor", _K),
    "KXCRITICSACTR": ("critics-choice", "actress", _K),
    "KXCRITICSSUPACTO": ("critics-choice", "supporting actor", _K),
    "KXCRITICSSUPACTR": ("critics-choice", "supporting actress", _K),
    "KXGRAMAOTY": ("grammys", "album of the year", "grammy"),
    "KXGRAMROTY": ("grammys", "record of the year", "grammy"),
    "KXGRAMSOTY": ("grammys", "song of the year", "grammy"),
    "KXGRAMBNA": ("grammys", "new artist", "grammy"),
    "KXNFLMVP": ("nfl", "mvp", _K),
    "KXNFLOPOTY": ("nfl", "offensive-player", _K),
    "KXNFLDPOTY": ("nfl", "defensive-player", _K),
    "KXNFLOROTY": ("nfl", "offensive-rookie", _K),
    "KXNFLDROTY": ("nfl", "defensive-rookie", _K),
    "KXNFLCOTY": ("nfl", "coach", _K),
    "KXNFLCPOTY": ("nfl", "comeback player", _K),
    "KXNBAMVP": ("nba", "mvp", _K),
    "KXNBAROY": ("nba", "rookie", _K),
    "KXNBADPOY": ("nba", "defensive player", _K),
    "KXNBACOY": ("nba", "coach", _K),
    "KXNFLDRAFTPICK": ("nfl-draft", "pick", "pick"),
    "KXHEISMAN": ("heisman", "winner", "season-end"),
}


# Series that hold a whole show, one event per category. The category is read from the title.
KALSHI_SHOWS: dict[str, str] = {
    "KXGGWINNER": "golden-globes", "KXBAFTA": "bafta", "KXGRAMMY": "grammys", "KXSAGAWARD": "sag",
}
SHOW_PREFIX = r"^(golden globe winner:|bafta for|grammy winner\s*[:·]|actor award for)"


def slug(text: str) -> str:
    """Return a comparable slug of a category name."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def _category(text: str) -> str:
    text = re.sub(r"\b(winner|best|film award|achievement in|outstanding)\b", " ", text.lower())
    text = re.sub(r"[?:–—-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^act(or|ress) in a movie ", r"act\1 ", text)
    text = re.sub(r"(animated|international|documentary) feature film$", r"\1 feature", text)
    text = re.sub(r"(supporting act(or|ress)|screenplay|score|song) motion picture$", r"\1", text)
    return slug(text)


def contest_id(show: str, category: str, year: int) -> str:
    """Return the canonical identifier of a contest."""
    return f"{show}/{slug(category)}/{year}"


def from_polymarket(title: str, award_year: int | None) -> str | None:
    """Map a Polymarket event title to a contest, or `None` when it is not a single-winner award."""
    text = unicodedata.normalize("NFKC", title).replace("’", "'").strip().lower()
    if award_year is None or (REJECT.search(text) and not MOST_OK.search(text)):
        return None
    for show, pattern in SHOWS:
        match = re.match(rf"({pattern})( 20\d\d)?\s*:\s*(.+)$", text)
        if match:
            category = _category(match.group(match.lastindex))
            return contest_id(show, category, award_year) if category else None
    for show, pattern, template in SPORTS:
        match = re.search(pattern, text)
        if match:
            groups = [g for g in match.groups() if g and not re.fullmatch(r"nfl|pro football", g)]
            return contest_id(show, template.format(*groups), award_year)
    return None


def from_kalshi(event_ticker: str) -> str | None:
    """Map a Kalshi event ticker to a contest, or `None` when the series is not in the registry."""
    series, *rest = event_ticker.split("-")
    if series not in KALSHI_SERIES:
        series = f"KX{series}"
    if series not in KALSHI_SERIES or not rest or not rest[0].isdigit():
        return None
    show, category, scheme = KALSHI_SERIES[series]
    number = int(rest[0])
    if scheme == "grammy":  # Kalshi numbers recent Grammys by ceremony: the 69th is held in 2027
        return contest_id(show, category, number + 1958) if number > 60 else None
    if scheme == "season-end":  # KXHEISMAN-27 is the trophy handed out in December 2026
        return contest_id(show, category, 1999 + number)
    if scheme == "pick":
        return contest_id(show, f"pick {rest[1]}", 2000 + number) if len(rest) > 1 else None
    return contest_id(show, category, 2000 + number) if len(rest) == 1 else None


# --- Candidates ---
PLACEHOLDER = re.compile(
    r"^(?:(?:film|movie|actor|actress|director|player|person|artist|nominee|song|album|show|team|candidate|"
    r"individual|coach|option|series|name|title) [a-z0-9]{1,2}|"
    r"x{3,}|tbd|other|another .*|any other.*|the field|field)$",
    re.I,
)
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "the", "a", "and"}


def normalize_name(name: str) -> str:
    """Return a candidate name without accents, punctuation, parentheses, articles or generational suffixes."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"\s*\([^)]*\)", "", text).replace("&", " and ")
    text = re.sub(r"['’`.]", "", text)
    tokens = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join([t for t in tokens if t not in SUFFIXES] or tokens)


def from_kalshi_show(event_ticker: str, title: str) -> str | None:
    """Map an event of a whole-show series, e.g. 'KXGGWINNER-DACTO27', using its title."""
    series, _, tail = event_ticker.partition("-")
    year = re.search(r"(\d\d)$", tail)
    category = re.sub(SHOW_PREFIX, "", title.strip().lower())
    if series not in KALSHI_SHOWS or not year or category == title.strip().lower():
        return None
    # Kalshi writes "actor in a motion picture - drama" where Polymarket writes "actor - drama".
    category = re.sub(r"(act(?:or|ress)) in a motion picture", r"\1", category)
    category = re.sub(r"(act(?:or|ress)) in a television series", r"\1 television", category)
    category = re.sub(r"(act(?:or|ress)) in a limited", r"\1 limited", category)
    category = category.replace("on tv", "television").replace("series - limited series", "limited series")
    number = int(year.group(1))  # the Grammys are numbered by ceremony, as in `from_kalshi`
    return contest_id(KALSHI_SHOWS[series], _category(category), number + (1958 if series == "KXGRAMMY" else 2000))


def is_placeholder(name: str) -> bool:
    """Return whether an outcome stands for 'anyone else' or an unassigned slot."""
    return not str(name).strip() or bool(PLACEHOLDER.match(str(name).strip()))
