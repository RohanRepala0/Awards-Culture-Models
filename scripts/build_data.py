"""Rebuild data/ from the public sources. Settled prices are cached, so a second run is quick."""

from podium import precursors
from podium.api import DATA
from podium.history import build


def main() -> None:
    history, skipped = build()
    history.to_csv(DATA / "history.csv", index=False)
    skipped.to_csv(DATA / "history_skipped.csv", index=False)
    print(f"history: {history['contest'].nunique()} contests kept, reasons for the rest in history_skipped.csv")
    data, coverage = precursors.build(precursors.load_pages(), precursors.load_nominees())
    data.to_csv(DATA / "oscar_precursors.csv", index=False)
    missing = coverage[coverage["winners_found"] == 0]
    print(f"precursors: {len(data)} nominees; award-years with no winner parsed: {len(missing)}")


if __name__ == "__main__":
    main()
