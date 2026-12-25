"""Oscar nominees with the precursor awards each one won beforehand.

Labels come from DLu/oscar_data. Precursor winners are parsed from Wikipedia's award tables, where winners are the
bold, shaded cells. Everything here is public before the Oscars, so the features leak nothing.
"""

from __future__ import annotations

import csv
import io
import re
from urllib.parse import quote

import pandas as pd

from .contests import contest_id, normalize_name
from .http import FetchError, fetch, fetch_json

OSCARS = "https://raw.githubusercontent.com/DLu/oscar_data/main/oscars.csv"
WIKI = "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&redirects=1&prop=revisions&rvprop=content&rvslots=main&titles="
FIRST_FILM_YEAR = 2000

CATEGORIES = {
    "BEST PICTURE": "picture",
    "DIRECTING": "director",
    "ACTOR IN A LEADING ROLE": "actor",
    "ACTRESS IN A LEADING ROLE": "actress",
    "ACTOR IN A SUPPORTING ROLE": "supporting actor",
    "ACTRESS IN A SUPPORTING ROLE": "supporting actress",
}
_SAG = "Actor Award for Outstanding Performance by a "
_CCA = "Critics' Choice Movie Award for Best "
_GG = "Golden Globe Award for Best "
_BAFTA = "BAFTA Award for Best "
# Oscar category -> feature -> Wikipedia pages whose winner counts for that feature
PAGES: dict[str, dict[str, list[str]]] = {
    "picture": {
        "guild": [_SAG + "Cast in a Motion Picture"],
        "industry": ["Producers Guild of America Award for Best Theatrical Motion Picture"],
        "bafta": [_BAFTA + "Film"],
        "critics": [_CCA + "Picture"],
        "globe": [_GG + "Motion Picture – Drama", _GG + "Motion Picture – Musical or Comedy"],
    },
    "director": {
        "guild": [
            "Directors Guild of America Award for Outstanding Directorial Achievement in Theatrical Feature Film",
        ],
        "bafta": [_BAFTA + "Direction"],
        "critics": [_CCA + "Director"],
        "globe": [_GG + "Director"],
    },
    "actor": {
        "guild": [_SAG + "Male Actor in a Leading Role"],
        "bafta": [_BAFTA + "Actor in a Leading Role"],
        "critics": [_CCA + "Actor"],
        "globe": [_GG + "Actor in a Motion Picture – Drama", _GG + "Actor in a Motion Picture – Musical or Comedy"],
    },
    "actress": {
        "guild": [_SAG + "Female Actor in a Leading Role"],
        "bafta": [_BAFTA + "Actress in a Leading Role"],
        "critics": [_CCA + "Actress"],
        "globe": [
            _GG + "Actress in a Motion Picture – Drama",
            _GG + "Actress in a Motion Picture – Musical or Comedy",
        ],
    },
    "supporting actor": {
        "guild": [_SAG + "Male Actor in a Supporting Role"],
        "bafta": [_BAFTA + "Actor in a Supporting Role"],
        "critics": [_CCA + "Supporting Actor"],
        "globe": [_GG + "Supporting Actor – Motion Picture"],
    },
    "supporting actress": {
        "guild": [_SAG + "Female Actor in a Supporting Role"],
        "bafta": [_BAFTA + "Actress in a Supporting Role"],
        "critics": [_CCA + "Supporting Actress"],
        "globe": [_GG + "Supporting Actress – Motion Picture"],
    },
}
FEATURES = ["guild", "industry", "bafta", "critics", "globe"]


def plain(wikitext: str) -> str:
    """Return the visible text of a wikitext cell."""
    text = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<ref.*$", " ", wikitext, flags=re.S)
    text = re.sub(r"\{\{(?:sortname|sort name)\|([^|}]*)\|([^|}]*)[^}]*\}\}", r"\1 \2", text, flags=re.I)
    text = re.sub(r"\{\{sort\|[^|}]*\|(.*?)\}\}", r"\1", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    return re.sub(r"'{2,}|\{\{[^}]*\}\}|<[^>]+>|[†‡*§]", " ", text)


def parse_winners(wikitext: str) -> dict[int, list[str]]:
    """Return `{film year: [text of each winning cell]}` from an award page's tables."""
    winners: dict[int, list[str]] = {}
    year = None
    for line in wikitext.splitlines():
        if not line.startswith(("|", "!")):
            continue
        bare = re.sub(r"<ref.*", "", line)
        if re.search(r"rowspan|scope=.?row", line) or line.startswith("!"):
            text = re.sub(r"\{\{(?:center|small|nowrap)\|", " ", bare)
            stamp = re.search(r"(?:\||'''|\s)\s*((?:19|20)\d\d)(?:/\d+)?\s*(?:\]\]|'''|<|\(|\{|$|\|)", text)
            if stamp and not re.search(r"\(\d{4} film\)", stamp.group(0)):
                found = int(stamp.group(1))
                year = found if year is None or found >= year else year  # tables ascend; "1917" is a film
        if year is None or not re.search(r"background[^|]*", line, re.I):
            continue
        for cell in re.split(r"\|\|", bare):
            shaded = re.search(r"background(?:-color)?\s*[:=]\s*[\"']?\s*#?(\w+)", cell, re.I)
            if shaded and "'''" in cell and shaded.group(1).lower() not in ("eee", "eeeeee"):
                content = cell[shaded.end():].split("|", 1)[-1]
                text = plain(content).strip()
                if text and not re.fullmatch(r"[\d\s()a-z]*", text):
                    winners.setdefault(year, []).append(text)
    return winners


def matches(nominee: str, cells: list[str]) -> bool:
    """Return whether a nominee is named in any winning cell."""
    key = normalize_name(nominee)
    return bool(key) and any(f" {key} " in f" {normalize_name(cell)} " for cell in cells)


def load_nominees() -> pd.DataFrame:
    """Return the nominees of the six modelled categories, one row each."""
    rows = []
    for row in csv.DictReader(io.StringIO(fetch(OSCARS).decode()), delimiter="\t"):
        category = CATEGORIES.get(row["CanonicalCategory"])
        if category is None or not row["Year"][:4].isdigit() or int(row["Year"][:4]) < FIRST_FILM_YEAR:
            continue
        film_year = int(row["Year"][:4])
        person = row["Nominees"].replace("|", " & ") or row["Name"]
        rows.append({
            "contest": contest_id("oscars", category, film_year + 1),
            "category": category,
            "film_year": film_year,
            "candidate": row["Film"].split("|")[0] if category == "picture" else person,
            "won": int(row["Winner"] == "True"),
        })
    return pd.DataFrame(rows)


def load_pages() -> dict[str, str]:
    """Return `{page title: wikitext}` for every precursor award, read in one batched request."""
    titles = sorted({t for pages in PAGES.values() for ts in pages.values() for t in ts})
    payload = fetch_json(WIKI + quote("|".join(titles)))["query"]
    renamed = {r["to"]: r["from"] for key in ("normalized", "redirects") for r in payload.get(key, [])}
    pages = {p["title"]: p["revisions"][0]["slots"]["main"]["content"] for p in payload["pages"] if "revisions" in p}
    pages = {renamed.get(title, title): text for title, text in pages.items()}
    if missing := set(titles) - set(pages):
        raise FetchError(f"Wikipedia returned no page for: {', '.join(sorted(missing))}")
    return pages


def build(pages: dict[str, str], nominees: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return nominees with precursor features, and the coverage: winners parsed per award per year."""
    winners = {title: parse_winners(text) for title, text in pages.items()}
    data, coverage = nominees.copy(), []
    for feature in FEATURES:
        data[feature] = 0
    for (category, year), group in nominees.groupby(["category", "film_year"]):
        for feature, titles in PAGES[category].items():
            cells = [c for t in titles for c in winners.get(t, {}).get(year, [])]
            hit = [int(any(matches(n, cells) for n in name.split(" & "))) for name in group["candidate"]]
            data.loc[group.index, feature] = hit
            coverage.append({
                "category": category, "film_year": year, "feature": feature,
                "winners_found": len(cells), "nominees_matched": sum(hit),
            })
    return data, pd.DataFrame(coverage)
