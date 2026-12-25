"""Reproduce the README's maker-versus-taker table. Set PODIUM_CACHE to a folder so reruns are fast."""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from podium import contests
from podium.tape import add_results, load_event, summarize

# Series used for the 2026 Golden Globes only; the live registry holds their replacement.
contests.KALSHI_SERIES.update({
    "KXGGDIR": ("golden-globes", "director", "award"),
    "KXGGDRAMAFILM": ("golden-globes", "motion picture drama", "award"),
    "KXGGDRAMAFILMACTO": ("golden-globes", "actor drama", "award"),
    "KXGGMCOMFILMACTR": ("golden-globes", "actress musical or comedy", "award"),
})
EVENTS = """KXCRITICSPIC-26 KXCRITICSACTO-26 KXCRITICSACTR-26 KXCRITICSDIR-26 KXCRITICSSUPACTR-26 KXGGDIR-26
KXGGDRAMAFILM-26 KXGGDRAMAFILMACTO-26 KXGGMCOMFILMACTR-26 KXOSCARPIC-26 KXOSCARDIR-26 KXOSCARACTO-26 KXOSCARACTR-26
KXOSCARSUPACTO-26 KXOSCARSUPACTR-26 KXOSCARCINE-26 KXOSCARSPLAY-26 KXOSCARPIC-25 KXOSCARACTO-25
KXOSCARACTR-25""".split()

if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        trades = pd.concat(pool.map(lambda event: load_event(event, top=4), EVENTS), ignore_index=True)
    trades = add_results(trades)
    print(len(trades), "trades,", trades["contest"].nunique(), "contests; cents per contract")
    print(summarize(trades).round(2).to_string(index=False))
    before = trades[trades["phase"] == "before"].copy()
    before["taker_paid"] = pd.cut(before["taker_price"], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    print(summarize(before, "taker_paid").round(2).to_string(index=False))
