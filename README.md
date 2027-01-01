# podium

Research toolkit for awards and draft prediction markets (Oscars, Golden Globes, Critics Choice, BAFTA, Grammys,
NFL and NBA awards, Heisman, NFL Draft) on **Kalshi**, **Polymarket** and **Novig**.

It reads live prices, matches the same contest and candidate across venues, looks for mispricing after fees, and
backtests on 272 settled contests. It **cannot place a real order**: bets go to a paper ledger.

## Use it

```bash
pip install -e '.[dev,mcp]'

podium scan --show golden-globes          # value bets and cross-venue hedges right now
podium scan --show golden-globes --paper  # ...and record the value bets as paper bets
podium quotes --show oscars -o quotes.csv # save prices; reuse with `scan --quotes quotes.csv`
podium calibration --days 7               # price against actual win rate, a week before the show
podium backtest --days 7                  # walk forward, one ceremony night at a time
podium oscars --days 1                    # does a precursor-award model beat the market?
podium favorites --preview                # what the frozen favorites rule would buy now; records nothing
podium favorites                          # record its paper bets, only while a show's entry window is open
podium favorites --report                 # score them
podium audit                              # look for faults in the data before trusting a test on it
podium check ideas/awards-risers.toml     # test your own betting idea; see "Check an idea"
podium ideas                              # every idea checked so far
podium tape KXOSCARDIR-26                 # maker and taker profit on a settled Kalshi event
podium ledger --settle golden-globes/director/2027 "Christopher Nolan"

claude mcp add podium -- podium-mcp       # let an agent use it (read-only)
python scripts/build_data.py              # rebuild data/
python scripts/build_culture.py --work culture.jsonl  # rebuild data/culture.csv (about 90 minutes; resumes)
python scripts/netflix_forward.py --work forward.jsonl  # weekly paper score of the US Netflix rule
python scripts/first_day_study.py --holdout --work firstday.jsonl  # rebuild the Billboard and Spotify test below
python scripts/netflix_model_study.py --holdout --work model.jsonl --charts DIR  # rebuild the Netflix model test below
python scripts/netflix_study.py --holdout --work netflix.jsonl  # rebuild the Netflix #2 test below
python scripts/draft_news_study.py        # rebuild the draft news test below
python scripts/globes_study.py            # rebuild the Globes-to-Oscars test below
python scripts/resting_study.py           # rebuild the resting-order test below (slow the first time)
python scripts/tomatometer_study.py --holdout  # rebuild the Rotten Tomatoes price test below
python scripts/routine_study.py --holdout    # rebuild the daily and weekly favorites test below (slow the first time)
python scripts/weather_study.py --holdout    # rebuild the weather forecast test below
python scripts/consistency_study.py       # rebuild the contradictory-prices check below
python scripts/reward_study.py            # rebuild the liquidity-reward test below (--minutes, --live CSV)
python scripts/maker_study.py             # rebuild the maker-versus-taker table below
```

Kalshi and Polymarket need no key. Novig signs every request, so create a read-only `trading::read` key and set
`NOVIG_KEY_ID` and `NOVIG_PRIVATE_KEY` (path to the PEM file). Without them Novig is skipped with a notice.

## Check an idea

Write the rule in a small file, copying one from `ideas/`, and run `podium check` on it. It covers awards (Polymarket,
2024 to 2026) and culture (Kalshi's music charts, Netflix ranks, album sales and review scores).

```toml
name = "Culture risers"
why = "Casual traders may react slowly to early chart data."
data = "culture"      # or "awards"
days = 1              # bet this long before the close: awards 1, 7 or 30; culture 1, 3 or 7
side = "yes"          # yes, no or either
min_price = 0.10
max_price = 0.90
since_days = 3        # optional: compare with the price this many days before the close...
min_move = 0.10       # ...and only buy what rose at least 10c
expect = 6            # profit you hope for, in cents per $1 contract after costs
```

Optional: `pick` (`all`, or one bet per contest on the `favorite` or `longshot`), `shows`, `max_spread` (10c unless
set) and `max_move`.

0. **Data.** The data is audited first. Any fault stops the check (see "Check the data").
1. **Size.** From prices alone, could this many bets show the profit you hope for? If not it stops, no result read.
2. **Older dates.** The rule must make money after spread and fees on the oldest two thirds.
3. **Sealed dates.** `--open-sealed` reads the newest third, once per rule, and only if step 2 made money. To pass, it
   must make money there and the range over all dates must stay above zero.

Each new rule raises the bar for the next, since trying many makes a lucky one likely. Rewording a name does not
count as a new rule; changing a number does. The log is `data/ideas.csv`; commit it after every check.

The report also has a **luck** line for rules that pick among prices: how often bets drawn at random at the same prices
did as well. It is a yardstick, not part of the verdict. The log keeps a short hash of the data file each test read.

What it cannot do: hide the sealed results from someone who opens the data files, or make old data new. Earlier tests
already looked at the awards history and at some recent culture markets. So the best verdict is "worth paper testing".

## Check the data

`podium audit` reads every row and looks for repeated candidates, one contest under two names, impossible prices, prices
from after the close, results that disagree, two winners where one is possible, and earlier prices that know too much about
the result. `--charts DIR` also compares Kalshi's Netflix winners with Netflix's own files. Contests that the other source
does not cover are reported as unknown, never as a match.

First run, 28 December 2026:

- **Results hold up.** All 278 Netflix weeks with a recorded winner agree with Netflix's charts (274 outright, four after
  reading small title differences by hand). All 18 Oscar winners that could be compared agree; 40 more, mostly craft
  awards, are not in the other list. Of 289 Billboard weeks, 272 agree with Wikipedia's lists
  outright and four after reading; an unlisted title won the other 13. `podium audit --billboard` repeats this. Spotify,
  album-sales and review results (455 contests) have not been checked, for lack of an open source.
- **Two titles were listed twice by Kalshi**, five repeated rows in all, now named apart. All were losing markets with bids
  of zero, and no finding changes.
- **"Top Global Netflix" follows the English-language chart.** The rules only say "Top 10 Global". In 13 of 87 weeks a
  title in another language was bigger and did not count. Read this before trading those markets.
- In 32 Netflix weeks none of the titles in our data won, so buying any of them lost. The tests count those losses;
  three first-day tests did not until 29 December 2026 (finding 14).

## What the data says so far

Settled Polymarket contests, March 2024 to April 2026.

**1. A week out, strong favourites look underpriced.** Candidates above 75c won 81 of 82 times; the prices implied 72.
It holds with the data filters switched off (85 of 86). One day out the gap shrinks to 97 of 103 against 92 implied.

Treat it as a hypothesis, not an edge:

- **It did not repeat on new shows.** On Kalshi, favorites at the 2025 Globes, 2025 Critics Choice and 2025 and 2026
  BAFTAs, none of them among those 82, won 22 of 28 when 24.4 were needed to break even after costs (see 7).
- It is the most striking of 24 price bands examined, and the 75c cut-off was picked after seeing the data.
- The 82 favourites fall on 16 nights, and one sweep decides several at once, so the exact p-value (0.0003, which
  assumes independence) overstates the evidence.
- The walk-forward model built on it returned +15.7% per dollar on 57 bets, with a 95% interval of -7.6% to +32.3%.
- History has no order books. The backtest assumes a 1c half-spread; thin markets are often wider.

**2. Precursor awards do not beat the Oscar market.** Guild, BAFTA, Critics Choice and Globe wins alone pick the
winner about 78% of the time. On the 18 contests with prices, the market's log loss was better (0.32 against 0.41)
and blending the two did not help. The market already knows who won the guild awards.

**3. Kalshi and Polymarket agree closely.** Hedges that clear fees were worth under 1c per contract when checked on
25 December 2026, for money tied up until the show.

**4. Resting orders beat crossing the spread, but passive quoting alone is not a proven profit.** Measured on 205,949
Kalshi trades in 20 settled contests (2025 and 2026 shows), in cents per contract with 95% intervals:

| Phase | Maker, against the price 1h later | Maker, held to settlement | Taker, after fees |
| - | - | - | - |
| Before the show's date | 0.02 [-0.25, 0.26] | 1.11 [-0.92, 3.05] | -1.88 [-3.86, 0.18] |
| Show day, before 23:00 UTC | 0.16 [-0.14, 0.47] | 1.90 [-0.15, 4.17] | -2.67 [-4.86, -0.40] |
| Live | -0.73 [-1.90, 0.21] | 2.39 [1.39, 3.59] | -2.99 [-4.32, -1.89] |

Before the show, takers paying up to 10c lost 4.7c per contract and takers paying over 90c made 3.7c. No contest in the
sample had a late upset big enough to test that second number, so its interval is too narrow. The sample is the latest
2,000 trades per phase in each contest's four most traded markets. A fill you would have got is not the same as the
average maker's fill.

Kalshi charges makers nothing on its Oscar, Globe, Critics Choice, BAFTA and Grammy series, but does on NFL MVP and
Heisman (`fee_type` in its API, December 2026). The tape figures leave maker fees out.

**5. Oscar prices do not adjust slowly after the Golden Globes.** Across the 2025 and 2026 shows, 26 Globe winners rose
11.2c [8.5, 14.0] in their Kalshi Oscar market during the show, then moved 0.5c [-1.3, 2.7] over the next week. Buying
at the ask once the show ended and selling at the bid a week later lost 4.2c per contract [-6.2, -1.8] after fees, and
lost in both years. The rule was fixed before the prices were read (`scripts/globes_study.py`). Two nights is a small
sample, and Kalshi had no market for two of the winners, so a small lag cannot be ruled out; one big enough to pay the
costs of crossing the spread did not show up.

**6. Trading NFL Draft reports after they are published loses to costs.** Of 37 directional reports on Pro Football Rumors
in April 2026, buying the side each favored on Kalshi five minutes after publication and selling within 24 hours lost
8.7c per contract [-15.2, -4.7], and 6.3c without one contract quoted 95c wide. Mid prices did drift 1.5c [0.1, 3.5]
the way the report pointed, less than it costs to trade: the 16 reports with spreads of 2c or less still lost 3.8c
[-7.8, -0.4]. The claims and rule were fixed before the prices were read (`scripts/draft_news_study.py`,
`data/draft_reports.csv`). It is one draft, one aggregator that often trails the original post, and claims coded by one
reader.

**7. Resting orders do not improve the favorites trade.** Across 73 Kalshi favorites on 8 award nights, a bid 1c above
the best bid earned 0.2c less per order than paying the ask [-2.7, 2.2]. It filled 75% of the time; 50 of the 55 filled
won, and so did 17 of the 18 missed. Counting only trades printed below the bid, a rough allowance for the queue ahead,
it earned 3.1c less [-6.0, 0.4]. Paying the ask made 5.2c [-6.6, 12.8]: 67 won against 63.2 to break even. All 45 on the
nights that suggested the idea won; the other four nights lost money. The rule was fixed first, except that BAFTA orders
are now cancelled before its afternoon show and the split by show was added afterwards (`scripts/resting_study.py`).

**8. Rotten Tomatoes scores are not priced too high.** The idea was that fans are too hopeful, so buying NO five days
before settlement should pay. It lost 7.1c per contract on the first 63 films and 5.5c on 34 held back until that was
recorded: -6.6c overall [-16.0, 2.9]. Buying YES lost 1.0c [-10.4, 8.4]. Final scores landed 0.6 points from the score
the prices implied [-0.8, 2.1], so there is no visible lean either way (`scripts/tomatometer_study.py`).

**9. Kalshi's liquidity rewards do not obviously pay a small account to quote.** In December 2026 Kalshi paid about $100
a day per Rotten Tomatoes market for resting orders. In one snapshot of 95 mid-priced markets, 100 contracts on each
side (about $97) would have earned $5.27 a day on average, half of that at the median. Replayed on 17 settled films with
hourly quotes, the same orders lost $22 per market-day at the back of the queue [-32, -14] and $2 at the front [-12, 8].
Refreshing every minute did not rescue it: -$28 at the back [-35, -21], with 1 film of 17 up. The front made $10
[-15, 48], but all of that was one film, Avengers: Doomsday; the other 16 lost $2,310 between them. Small accounts sit
near the back. Fourteen live samples over 2 hours 38 minutes (overnight on December 25, with one
37-minute gap) put the reward at $4.47 a day on average and $2.39 at the median across 99 mid-priced markets, which
does not cover the back-of-queue loss. One quiet holiday night says little about busier hours. The program is due to end on
January 1, 2027 (`scripts/reward_study.py`).

**10. Favorites do not pay on daily and weekly markets.** The awards rule, applied to one favorite per event across
weather, commodities, economics, politics, entertainment and finance (eight weeks, no sports or crypto), made 2,042
bets on 57 dates. It lost 2.0c per contract [-3.3, -0.7]: 2.8c on the early dates and 1.5c on the sealed later ones.
Before costs it made 0.4c [-1.0, 1.7], so prices were about right and the spread and fee were the loss. No category
or price range had a clear profit (`scripts/routine_study.py`).

**11. Free weather forecasts lose to Kalshi's temperature prices.** Five public models, corrected for each city's recent
errors and averaged half and half with the market price, chose 1,657 bets on daily highs and lows in 20 cities. They
expected 11c a contract and lost 3.5c [-5.3, -1.8], the same on early and sealed dates. Highs and lows both lost. The
forecasts were 24 hours old by design; a fresher feed might do better, but adding these made prices less accurate, not
more (`scripts/weather_study.py`).

**12. Prices within an event almost never contradict each other.** One look at each of 2,235 temperature events and 338
"above X" ladders found one locked-in profit after fees, 1.4c, before rounding (`scripts/consistency_study.py`).

**13. Favorites do not pay on culture markets either.** The first idea put through `podium check`: one favorite per
event, three days out, across 1,054 Kalshi chart, streaming, album-sales and review events. On the older dates it won
359 of 379 when 361.1 were needed, -0.5c a contract after costs [-3.3, 1.8, a 98.3% range] and +1.8c before. It failed
there, so the sealed dates stayed closed. An edge under about 3c could have been missed. Two "buy what just rose" ideas,
one on culture and one on awards, stopped earlier: 75 and 35 bets cannot show the profit hoped for.

**14. Selling "#2 on Netflix" titles on opening day: a lead in the US, a loss worldwide.** The idea is from
[kalshi-netflix-data](https://github.com/taytay135792/kalshi-netflix-data): offer to sell YES at 0.65 x mid + 10c in a
market's first 24 hours. It failed the pass mark, which needed the worldwide markets, new to that author, to make money.

| Resting offers, cents per contract | Older weeks | Sealed weeks |
| - | - | - |
| US, 98.75% range | +9.7 [1.1, 17.3] | +11.4 [-0.2, 22.0] |
| Worldwide, 98.75% range | -11.1 [-27.2, 6.7] | -22.8 [-46.8, 3.3] |

Together: +4.3c [-2.9, 11.0]. US alone, looked at afterwards: +10.2c [3.5, 16.4] on 55 weeks, $436 in all or about $8 a
week at 25 contracts a title. Without the best three weeks it made 8.4c [3.1, 13.7, a 95% range]. But the rule was first
chosen on most of those same US weeks, so only new US weeks can settle it (`scripts/netflix_study.py`).

*Corrected 29 December 2026.* An independent review found that the test dropped 42 weeks won by a title Kalshi had not
listed. All listed titles lost in those, so leaving them out used the result to choose the sample. The US figure was
+8.2c before and the worldwide one was worse. The verdict did not change. Findings 16 and 17 had the same fault.

**15. Have the edges been traded away?** Mixed. Spreads on culture favorites fell from about 7c in early 2024 to 2c in
July 2026, a sign of more competition. But what favorites made before costs rose and fell without a trend, and neither
Netflix group shows a clear change between its halves (`scripts/netflix_study.py --patched`).

**16. The first-day gap does not carry over to Billboard.** The Netflix rule, unchanged, on weekly #1 song, #2 song and #1
album markets lost 3.8c a contract on older weeks and 16.8c [-32.4, -0.8] on sealed ones; -9.6c [-20.8, 1.6] over 95
weeks with a sale (99.17% ranges). Spotify's weekly top song had only 161 contracts in 13 weeks, too few to judge
(`scripts/first_day_study.py`).

**17. A model of Netflix's chart history does not beat Kalshi's prices.** Built on 2021-24 charts, it clearly beat a simple
rank rule before Kalshi listed these markets. Mixed half and half with opening-day prices for the weekly US #1 and #2, it
made them slightly less accurate in all four markets (log loss gain -0.052 [-0.113, 0.022], 139 events, 99.29%
range). Its 103 bets expected 13.7c a contract and made 1.9c [-7.0, 10.7], about even. Another 176 events never had a
usable book in their first 24 hours, so they were left out (`scripts/netflix_model_study.py`).

**18. The first-day rule loses on the "#1 on Netflix" markets.** Same chart, same buyers, twice the weeks. The unchanged
rule lost 3.4c a contract on the older 66 weeks [-11.6, 4.5, a 99.38% range], for shows and movies alike, so it failed and
the sealed weeks stay closed. Of four groups it was carried to (worldwide, Billboard, Spotify, #1), none has passed. Either
something is special about US #2 markets or that result is partly luck (`scripts/netflix_top_study.py`).

## Ideas found elsewhere, 29 December 2026

From papers, articles and traders' posts. X, LinkedIn and Reddit posts could not be read without signing in. No source shows
an audited profit after costs in awards or chart markets, and people who lost money rarely write about it.

| Idea | Evidence | Can we test it now? |
| - | - | - |
| Offer NO on culture titles priced 30c to 60c | A [study](https://conference.nber.org/conf_papers/f243677.pdf) finds YES 3 to 4.5 points too dear, before costs | No. About 140 of our contests qualify, enough to see 12c; 0c to 2c is likely after costs |
| Early review scores from Wikipedia's dated page history, for Rotten Tomatoes | None on profit. The data is free, openly licensed and time-stamped | Partly. About 100 films can show 14c, so only a large effect |
| Earnings-call words, a week early | A [new paper](https://arxiv.org/abs/2611.41813) reports +5.4c after fees on 291 calls, not yet repeated by others | Not pursued: outside awards and culture |
| Midweek album-sales projections | Claims by traders only | No. The source's terms bar collecting it |
| Copying skilled wallets | A press report on one study: about 60% of lucky winners later lost | Not worth it |

## How to run the next test

Use `podium check` when the rule only needs prices. When it needs other data (forecasts, news, trades), write a script and
keep to the same steps:

1. **Check that it can work before fetching a price.** `podium.power.smallest_edge(97)` says 97 one-contract-per-film
   bets near 50c can only reveal an edge of about 14c. Proving 3c takes about 2,200 independent bets near 50c, or 1,050
   near 86c. If the data cannot show an edge that size, measure something less noisy or do not run it.
2. **Write the rule and the pass mark in the script's docstring first.** Say what was changed later, and why.
3. **Hold back the newest third.** Record the first result, commit it, then open the rest once.
4. **Count each film, show or game once.** Levels of the same film win and lose together.
5. **Keep failures here.** By eight ideas there is already about a one in three chance that at least one looks good by luck.

## The favorites test

Frozen on 25 December 2026 in `podium/favorites.py`, before the shows that will judge it: one bet per contest on a
candidate with a mid price above 75c, spread of at most 10c, cost of at most 97c after fees, bought in the 36 hours from
00:00 UTC six days before the show's date.

| Show | Window opens (UTC) | Closes |
| - | - | - |
| Critics Choice | 28 Dec 2026 00:00 | 29 Dec 12:00 |
| Golden Globes | 4 Jan 2027 00:00 | 5 Jan 12:00 |
| Oscars | 8 Mar 2027 00:00 | 9 Mar 12:00 |

After a show, `podium closing` compares each paper bet with the last price before it, at 21:00 UTC on the day. It is reported
beside wins and losses and is not part of the pass mark.

Nothing runs by itself: `podium favorites` has to be run inside each window. Bets on one show, or on one film across
shows, win and lose together, so a clean sweep is weaker evidence than its count suggests.

## The tracking group

Since 1 January 2027 `podium track` records the favorite of every award contest at any price, in `data/tracking_ledger.csv`,
apart from the main test. It asks whether the 75c cut-off matters. It has no pass mark, so nothing in it can pass: a price
group that does well is an idea for a new test. In past contests a week out, after costs:

| Favorite's price | Won | Needed | Cents per contract |
| - | - | - | - |
| 40c to 50c | 8 of 22 | 10.0 | -9.1 |
| 50c to 60c | 20 of 35 | 19.9 | +0.4 |
| 60c to 75c | 28 of 42 | 28.9 | -2.1 |
| Above 75c | 72 of 73 | 64.1 | +10.9 |

Shows: Golden Globes, Grammys, NFL Honors, BAFTAs, Actor Awards, Oscars and the NFL Draft. `podium track --settle` reads
results from the exchanges. Critics Choice was missed, its window having closed. Shows without a date yet are not included.

## The Netflix first-day test

Frozen on 25 December 2026: the US rule from finding 14, unchanged, on the weekly #2 US show and movie events that open on
or after 26 December 2026. `scripts/netflix_forward.py` scores each one from public trades after it settles and adds it to
`data/netflix_forward.csv`. It is judged once, after 52 chart weeks, and passes if the whole 95% range is above zero.
On 29 December 2026, before any of its events had opened, its sample was corrected to include weeks won by an unlisted title.

## What came from sports-betting

[georgedouzas/sports-betting](https://github.com/georgedouzas/sports-betting) (MIT) is built around matches with fixed
outcomes. The ideas carry over; the data shape does not.

| Kept | Changed for awards |
| - | - |
| Separate stats and odds sources | One source class per venue; precursors are the "stats" |
| `X`, `Y`, `O` split, `fit` / `predict_proba` / `bet`, any scikit-learn classifier | One row per candidate, since the field changes every year |
| Probabilities normalized over exclusive outcomes, one bet per event | Same, within each contest |
| Bet against the consensus of other prices | The venue being bought from is left out of the consensus |
| Time-ordered backtest | Split and bootstrapped by ceremony night |
| Name resolver that refuses ambiguous matches | Stricter, so shared surnames never pair |
| Bet identity, worst price, dry run by default | Paper ledger only |
| CLI and MCP server | Same operations in both |

From [kittyresearchlab/sports-research-skills](https://github.com/kittyresearchlab/sports-research-skills) (MIT), rewritten
for prices and contests: the data audit, checking results against a second source, tests that plant faults, the random-bet
yardstick, data hashes and the review steps in `CLAUDE.md`. Left out: its Reddit digest, which collects opinions rather
than testable data, and its exam, whose authors found that agents passed with or without the course.

From sports-betting, left out: driving a bookmaker's website with a browser (against most terms of service, and these venues have APIs),
in-play betting, and the football and basketball sources.

## Know before trading

- **Rules differ between venues.** Ties, postponements and "award not given" can settle differently. `hedged_pairs`
  returns both rule texts; read them.
- **Novig covers sports only.** It is no help on film or music awards. Its connector is tested against Novig's 30
  published signing vectors and documented responses, but has **not been run with a live key**, and its award
  market-type names are partly inferred. Check the first real output.
- **Insiders exist.** Draft picks leak, and Kalshi bars people with inside information from trading.
- **New listings.** Kalshi moved the 2027 Golden Globes into a new series. If a show looks empty, check the registry
  in `podium/contests.py`.

Oscar results: [DLu/oscar_data](https://github.com/DLu/oscar_data). Precursor winners: Wikipedia (CC BY-SA).
