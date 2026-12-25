import pytest

from podium.contests import from_kalshi, from_kalshi_show, from_polymarket, is_placeholder
from podium.resolver import pair


@pytest.mark.parametrize("title,year,expected", [
    ("Oscars 2027: Best Picture Winner", 2027, "oscars/picture/2027"),
    ("Oscars: Best Supporting Actor", 2025, "oscars/supporting-actor/2025"),
    ("Golden Globes: Best Actress in a Movie - Drama", 2025, "golden-globes/actress-drama/2025"),
    ("Golden Globes 2027: Best Actress – Drama Winner", 2027, "golden-globes/actress-drama/2027"),
    ("Critics Choice Awards 2027: Best Picture Winner", 2027, "critics-choice/picture/2027"),
    ("BAFTA Award: Best Film", 2025, "bafta/film/2025"),
    ("Pro Football: 2026 MVP Winner", 2027, "nfl/mvp/2027"),
    ("2027 Pro Football Draft: 1st Overall Pick", 2027, "nfl-draft/pick-1/2027"),
    ("NFL Defensive Rookie of the Year ", 2026, "nfl/defensive-rookie/2026"),
    ("NBA: 2026-27 MVP", 2027, "nba/mvp/2027"),
    # Not single-winner awards
    ("Oscars 2026: Best Picture Nominations", 2027, None),
    ("How many Oscars will 'Wicked' win?", 2025, None),
    ("Super Bowl LIX MVP", 2025, None),
    ("NBA Playoffs: Western Conference Finals MVP", 2026, None),
    ("2025 NFL Draft: Top 5 Picks Scenarios", 2025, None),
])
def test_polymarket_titles(title, year, expected):
    assert from_polymarket(title, year) == expected


@pytest.mark.parametrize("ticker,expected", [
    ("KXOSCARPIC-27", "oscars/picture/2027"),
    ("OSCARPIC-24", "oscars/picture/2024"),
    ("KXGRAMAOTY-69", "grammys/album-of-the-year/2027"),
    ("KXHEISMAN-27", "heisman/winner/2026"),
    ("KXNFLDRAFTPICK-27-1", "nfl-draft/pick-1/2027"),
    ("KXPGA-25", None),  # golf, not the Producers Guild
    ("KXOSCARPIC-27-ODY", None),
])
def test_kalshi_tickers(ticker, expected):
    assert from_kalshi(ticker) == expected


def test_placeholders():
    assert all(map(is_placeholder, ["Film X", "Player T", "Other", "xxxxx", "", "Movie A"]))
    assert not any(map(is_placeholder, ["Film Stars Don't Die", "Song Sung Blue", "The Odyssey", "Player One", "F1"]))


def test_pairing_variants():
    pairs, unpaired = pair(
        ["Cillian Murphy", "Robert Downey Jr.", "Javier Calvo & Javier Ambrossi", "Timothée Chalamet"],
        ["Cillian Murphy - Oppenheimer", "Robert Downey", "Javier Calvo and Javier Ambrossi", "Timothee Chalamet"],
    )
    assert len(pairs) == 4 and not unpaired


def test_pairing_refuses_lookalikes():
    assert pair(["Ben Affleck"], ["Casey Affleck"]) == ({}, ["Casey Affleck"])
    assert pair(["Josh Allen"], ["Keenan Allen"]) == ({}, ["Keenan Allen"])
    assert pair(["Dune: Part One"], ["Dune: Part Two"]) == ({}, ["Dune: Part Two"])
    assert pair(["Emilia Pérez", "Emma"], ["Emma Stone"]) == ({}, ["Emma Stone"])


@pytest.mark.parametrize("ticker,title,polymarket", [
    ("KXGGWINNER-DACTO27", "Golden Globe Winner: Best Actor in a Motion Picture – Drama", "Best Actor – Drama"),
    ("KXGGWINNER-TVDACTR27", "Golden Globe Winner: Best Actress in a Television Series – Drama",
     "Best Actress – Television Drama"),
    ("KXGGWINNER-TVL27", "Golden Globe Winner: Best Television Series - Limited Series",
     "Best Television Limited Series"),
    ("KXGGWINNER-TVSACTO27", "Golden Globe Winner: Best Supporting Actor on TV", "Best Supporting Actor – Television"),
    ("KXGGWINNER-SACTR27", "Golden Globe Winner:  Best Supporting Actress in a Motion Picture",
     "Best Supporting Actress – Motion Picture"),
])
def test_whole_show_series_agree_with_polymarket(ticker, title, polymarket):
    expected = from_polymarket(f"Golden Globes 2027: {polymarket} Winner", 2027)
    assert expected and from_kalshi_show(ticker, title) == expected
