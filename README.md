# trading-agents

### 🔴 Live link: **[jcosta92.github.io/trading-agents](https://jcosta92.github.io/trading-agents/)**

The live dashboard, updated every 15 minutes. Also:
[last-month preview](https://jcosta92.github.io/trading-agents/preview.html) ·
[research agents](https://jcosta92.github.io/trading-agents/classic.html) ·
[backtest report](https://jcosta92.github.io/trading-agents/backtest.html) ·
[status table](https://github.com/jcosta92/trading-agents/blob/bot-state/reports/BOTS.md) ·
[every fill](https://github.com/jcosta92/trading-agents/blob/bot-state/state/bots/fills.csv)

## The bot test (from 12 Oct 2026, open-ended): 2,262 bots, 448 strategy families

**Benchmarks:** three buy-and-hold yardsticks, EUR 5,000 each bought at the start (12 Oct 17:05 UTC) and held, with
the same costs: SPY (S&P 500), QQQ (Nasdaq-100) and VGK (European stocks). They are shown at the top of the dashboard's
family table and on its chart, and left out of every strategy statistic (averages, bots in profit, luck yardstick).

Every bot trades its own simulated **EUR 5,000** on real candles, buying and selling throughout the test. The test
was planned to end on 31 Dec 2026; since 24 Nov 2026 it has **no end date** (`end: null` in `config/bots.yaml`), so the
bots keep trading and the loop keeps restarting itself. A mid-point review ran on 12 Nov. (Until
13 Oct the bots had EUR 1,000 each; that day every bot was restarted from the 12 Oct start with EUR 5,000, so
all results cover the same window at the same size.)

- **Families, not bots.** A family is one published strategy: an open-source bot (Freqtrade, Jesse, QuantConnect,
  Hummingbot, Gekko, Zenbot, OctoBot, NautilusTrader, backtesting.py, Pionex/KuCoin bot types, ai-hedge-fund), a
  classic or TradingView system, a crypto or stock/ETF research paper or allocation model, or a small
  machine-learning model. Each family runs its source's default rules, unchanged, on
  several markets (usually 8 coins or 10 ETFs). That is a robustness check, not parameter fishing: a family is judged
  by its median bot and by how many of its bots make money, never by its single best bot.
- **The original 17 bots** (6 most-used bot strategies, 5 less common ones, 6 classic systems) are in
  [`config/bots.yaml`](config/bots.yaml); the other families, with source links and rules, in
  [`config/families.yaml`](config/families.yaml) and [`config/families.d/`](config/families.d).
- **Added 24 Nov 2026, replayed from the 12 Oct start** (203 families, 930 bots): Warren Buffett's strategies
  (small-cap value, the 90/10 advice, BRK-B, Berkshire 13F clone, "greedy when others are fearful", the Buffett
  indicator, Buffett's Alpha) and other famous investors (13F clones, lazy portfolios, Graham / Greenblatt /
  Piotroski / Lynch screens, S&P 500 anomalies) in [`10_investors.yaml`](config/families.d/10_investors.yaml), with
  point-in-time 13F and fundamentals data in [`config/investors/`](config/investors); 50 more open-source bot
  strategies (Freqtrade, Gekko, Zenbot, Hummingbot, Jesse, Lean...) in [`20_oss2.yaml`](config/families.d/20_oss2.yaml);
  50 TradingView and classic technical systems in [`30_ta2.yaml`](config/families.d/30_ta2.yaml); 44 asset-allocation
  and research strategies in [`40_taa2.yaml`](config/families.d/40_taa2.yaml). These bots joined late, but their
  replay uses only candles and data that were public at each moment, so they cover the same window as the others.
- **Added 16 Dec 2026** (24 families, 154 bots, [`50_tasc_quantpedia.yaml`](config/families.d/50_tasc_quantpedia.yaml)):
  17 strategies from *Technical Analysis of Stocks & Commodities* 2024-2026 (John Ehlers' Ultimate Channel and Bands,
  Precision Trend, Ultimate Oscillator, Projected Moving Average, dual rate of change, Reversion Index, Synthetic
  Oscillator, AutoTune and Adaptive SuperSmoother; Kaufman's three channel systems; Bufi's adaptive RSI threshold;
  Risk-On, Risk-Off, or Caution; One Percent A Week, original and adaptive), 5 from Quantpedia (Bitcoin's 21:00-23:00
  UTC window, multi-timeframe MACD, pre-holiday drift, QQQ / Bitcoin rotation, gold / Bitcoin dual momentum) and 2
  crypto papers (intraday time-series momentum, prospect theory). Only sources that state their entry and exit rules;
  the list was fixed before any replay and no family was dropped for its result. All of them replay
  from 12 Oct like the rest. The test starts on a Monday afternoon, so in the first week the One Percent A Week bots
  take the price at the start as the week's open.
- **Final GitHub sweep (13 Oct).** 23 more families, rules read from each project's source file: Freqtrade's
  sample strategy, Strategy002, UniversalMACD, MultiRSI, VolatilitySystem, NostalgiaForInfinity V1, ichiV1 and
  Obelisk Ichimoku Slow; Gekko's RSI Bull/Bear, TSI and Ultimate Oscillator; Zenbot's trend_ema; Hummingbot's
  MACD + Bollinger controller; NautilusTrader's EMA cross with ATR trailing stop; OctoBot's Dip Analyser;
  backtesting.py's multi-timeframe system (on ETFs); and the allocation models HAA, AAA, KDA, FAA, Composite and
  Accelerating Dual Momentum and Hierarchical Risk Parity. They start from the same 12 Oct replay start as the rest.
- **Reddit, social media and quant blogs (13 Oct).** 23 more families from the most upvoted Reddit strategy
  posts (searched with the free Reddit API through Composio), popular X / Instagram / TikTok / YouTube trading
  content, and quant blogs and papers: IBS lower-band mean reversion, multiple-lower-highs and reversal-day
  breakouts, the SPY 200-day band TQQQ/QQQ switch, HFEA, 9Sig, the Golden Butterfly, holding the largest
  company, Minervini's Trend Template, the 5-minute opening-range breakout, Turnaround Tuesday, FOMC-cycle even
  weeks, the Halloween indicator, the Santa Claus rally, the payday effect, the utilities rotation, sector
  seasonality, a multi-asset pullback, crypto turn of the month, the Bull Market Support Band, ICT Silver
  Bullet, Power of Stocks' 5 EMA and Trading Rush's MACD + 200 EMA. Where a source leaves a detail open, the
  choice made is written in the family's rules.
- **Gold futures from r/Daytrading (14 Oct).** Two day-trading setups on COMEX gold futures, long and short,
  with the rules taken from the posts and the authors' own replies: the first 15-minute inverse fair value gap
  of the Asia session with a 1:1 target and breakeven at 68% of the way
  ([u/Current_Heron3284](https://www.reddit.com/r/Daytrading/comments/1x3vqat/); two readings of "Asia"), and a
  candle fully outside yesterday's or the overnight high/low followed by a close back inside, 96/48 ticks,
  9-11 am New York ([u/tiffarooner](https://www.reddit.com/r/Daytrading/comments/1x5qopq/)). They trade COMEX
  Micro Gold (10 oz) in whole contracts at IBKR futures fees (USD 0.96 a contract per side) on 5-minute Yahoo
  GC=F candles; one contract is the smallest size, so with EUR 5,000 a trade usually risks 2-4% of equity.
- **OctoBot Grid and DCA modes (15 Oct).** OctoBot's two no-code modes with the defaults from its source: the grid
  (spread 1.5%, steps 0.5%, 20 buy orders, each fill mirrored 1% away) and the time-based DCA (a market buy every
  week, no exit; 1/12 of the capital per buy instead of OctoBot's fixed 50 units, which would leave 90% idle),
  each on the 8 coins. With them the test runs 37 Freqtrade, 5 Jesse and 3 OctoBot families.
- **Copy trading, "Sonic" both ways (17 Nov).** Two families that follow other traders instead of a rule set.
  (1) The MQL5 signal [Exness Sonic Strategy](https://www.mql5.com/en/signals/2347199) (Exness MT5, 1:200, gold,
  GBPJPY, crypto CFDs): a EUR 5,000 MetaTrader 5 account copying it from the start with MT5's default 95% load,
  paying the USD 30 monthly subscription. The trade list needs a login, so the copy is rebuilt from the public
  page's balance/equity series and withdrawals (fetched every cycle and kept in the state): between two samples
  the copy gains the copy ratio times the provider's equity change. (2) Five wallets on the Sonic blockchain,
  one bot each: the best traders of the three largest Shadow Exchange pools over the 30 days before the start,
  picked with data from before the start only by [`scripts/select_sonic_leaders.py`](scripts/select_sonic_leaders.py)
  (method and result in [`config/sonic_leaders.json`](config/sonic_leaders.json)). Each bot copies its wallet's
  USDC.e/S/WETH trades in proportion (the same share of its holdings as the wallet, read on chain just before
  each trade), 5 minutes later, paying the pool fee, price impact from the pool's liquidity and gas. All data
  comes free from the public signal page and Sonic's public RPC.
- **More copy trading: 7 MQL5 signals and 7 eToro accounts (17 Nov).** Picked from mql5.com's MT5 signal tiles
  and eToro, one bot each, replayed from the 12 Oct start. MQL5 (`mql5_signals`): NoPain MT5, RAZOR EA, Gold Reaper
  Goldtrade Pro Daytrade Pro, Dynamic Liquidity Intelligence HFM50 and XM100, Combo Profile 2026 and GoldWave,
  copied exactly like the Exness Sonic signal, each paying its own monthly subscription (USD 30-75). eToro
  CopyTrader: the Smart Portfolios [BigTech](https://www.etoro.com/smartportfolios/bigtech) and
  [AI-Revolution](https://www.etoro.com/smartportfolios/ai-revolution) (`etoro_smart_portfolios`) and the Popular
  Investors michal454, drcmart, smudliczek, cphequities and jeppekirkbonde (`etoro_popular_investors`). EUR 5,000
  is changed to USD at eToro's 0.75% conversion fee and the copy gains each account's published daily gain
  (time-weighted, so it follows every trade and rebalance in proportion; copying itself is free). The eToro API
  needs keys the workflow does not have, so a scheduled Claude task reads the gains once a day through the eToro
  connector and commits them to [`data/copy/etoro_gains.json`](data/copy/etoro_gains.json); the loop picks them up
  within 15 minutes.
- **QQQ options: noise band + opening-range breakout (23 Nov, trades from 23 Nov only).** Rules sent by the owner
  (`qqq_noise_orb_options`): opening range 9:30-9:45 NY; noise band = 20-session average move from the open at
  each minute x 1.25 (gap-adjusted, as in Zarattini, Aziz & Barbon's "Beat the Market"); 5-day ATR. Every 10
  minutes from 10:00 to 14:00 on the 1-minute close, buy calls above OR high + 0.3 ATR, the upper band and VWAP
  (puts mirrored), one trade a day, strike nearest the price, expiry the next session, limit at the mid (the
  option's last 1-minute print). Exits on QQQ's 1-minute closes: half of the best move given back after +4 ATR,
  stop at -10 ATR, otherwise 15:45. Contracts per trade: `params.contracts` in `config/families.yaml`. QQQ and
  option 1-minute candles from Yahoo (minutes replayed 20 minutes late, because option prints lag); QQQ's are kept
  in `state/bots/options/QQQ_1m.csv`. Every signal, buy and sell: `state/bots/options/qqq_noise_orb_options.csv`
  on `bot-state`. It cannot be replayed from 12 Oct: Yahoo keeps no option history that far back.
- **Qullamaggie breakouts (21 Dec, replayed from 12 Oct).** Kristjan Kullamägi's breakout setup as he wrote it up
  ([his blog](https://qullamaggie.com/my-3-timeless-setups-that-have-made-me-tens-of-millions/)), two bots that differ
  only in the trailing average (`qullamaggie_breakout.ma10` / `.ma20`). Universe: the S&P 1500 as listed on
  Wikipedia on 12 Oct, before the start ([`config/qullamaggie_universe.json`](config/qullamaggie_universe.json),
  built by [`scripts/build_qm_universe.py`](scripts/build_qm_universe.py)), so stocks added to the indexes during
  the test because they rose are not in it. Each evening: top 2% by 1-, 3- or 6-month return, a 30%+ move into a
  high 2 weeks to 2 months old, an orderly base (pullback at most 25%, higher lows, tightening range) riding the
  rising 10- and 20-day averages. Next day: buy stop at the 60-minute opening range high or the base's two-week
  high, whichever is higher, stop at the low of the day (never wider than the ADR), 0.5% of equity at risk and at
  most 20% in one stock; a third sold after three days with the stop moved to break even, the rest sold after the
  first close below the 10- or 20-day average. 60-minute candles, not his 1- or 5-minute ones, because Yahoo keeps
  5-minute data for only 60 days. Daily data for the ~1,500 stocks is fetched once a day; 60-minute candles only
  for the stocks set up that evening.
- **Everything is free.** No paid API or subscription: public-repository GitHub Actions minutes, free market data
  (Bitvavo, Kraken, Yahoo, including Yahoo's delayed gold futures; the public MQL5 signal pages, Sonic RPC and
  eToro's published daily gains for the copy bots) and scheduled Claude tasks.
- **Luck.** With ~2,260 bots, dozens will beat the market by chance. The dashboard shows a luck yardstick (how far the
  best bot would sit above the average with no skill at all) and the reviews correct for multiple testing.
- **No look-ahead.** Every signal and weight function is checked by `tests/test_families.py`: its value at a candle
  must be identical whether computed with or without the later candles.
- **Simulation.** Candles from Bitvavo (Kraken fallback) and Yahoo are replayed in order; resting orders fill when a
  candle trades through them, market orders at the next candle's open. Bitvavo fees (0.15% / 0.25%) or IBKR fees and
  FX, plus spread and slippage, on every fill. Long only: a strategy's short signal means "go to cash" (except
  the two gold-futures families, which go long and short on margin; only their P&L and fees move cash).
- **Where things are.** The bots' state, every fill (`state/bots/fills.csv`), the status table (`reports/BOTS.md`)
  and the dashboard pages live on the branch **`bot-state`**, which holds a single commit replaced every 15 minutes,
  so ~2,260 ledgers do not bloat the repository. The GitHub Pages site loads the latest page from that branch:
  `index.html` (live) and `preview.html` (the same bots replayed over the month before the test).
- **Running it.** The `bots` workflow loops every 15 minutes for ~5h40m, then starts its next run (free for a public
  repository); a scheduled check restarts it if the chain ever breaks.

## The research agents (background)

Eight slower systematic agents plus two buy-and-hold benchmarks also paper-trade alongside, run hourly by the same
loop (dashboard `docs/classic.html`). Each was also backtested over many years (`docs/backtest.html`); none beat
its benchmark after costs.

## The agents and their rules

| Id | Buy when | Sell when | Protective orders | Instruments, venue |
|---|---|---|---|---|
| `bench_sp500` | once, at the start | never | – | S&P 500 UCITS ETF (VUAA, Xetra), IBKR |
| `bench_btc` | once, at the start | never | – | BTC/EUR spot, Bitvavo |
| `trend_etf` | close > SMA(50) > SMA(200), 12-month return > 0, and a new 20-day closing high | SMA(50) < SMA(200) | trailing stop: highest close − 3×ATR(20) | 5 UCITS ETFs/ETCs (world, EM, EUR govt bonds, gold, commodities), IBKR |
| `trend_etf_t212` | same | same | same | same ETFs, Trading 212 |
| `factor_equity` | monthly: top-10 by momentum + value + quality, and close > SMA(200) | monthly: drops out of the top 25% | trailing stop: highest close − 3×ATR(20) | S&P 500 stocks, IBKR (fractional) |
| `crypto_trend` | close > highest high of the previous 20 days (Donchian breakout) | close < lowest low of the previous 10 days | stop 2×ATR(20) below entry | BTC/ETH perps at ≤ 1x, Kraken EEA |
| `rsi2_meanrev` | close > SMA(200) and RSI(2) < 10 | close > SMA(5) (take-profit order at the 5-day average) | stop 3×ATR(10); time exit after 10 business days | S&P 500 UCITS ETF, Trading 212 |
| `funding_carry` | 7-day average funding > 12%/yr: buy spot, short the same amount of perp | 7-day average < 4%/yr, or the last 24 h negative | collateral rebalance if the perp account passes 2x | BTC/ETH: Bitvavo spot + Kraken perp |
| `vrp_spreads` | 13 ≤ VIX ≤ its 1-year 95th percentile: sell a ~16-delta XSP put, buy one 0.5% lower, 30–45 days | – | take-profit at 50% of the credit; stop at 2× the credit or the index at the short strike; time exit at 21 days to expiry | XSP options, IBKR |
| `llm_news` | a headline labelled material (≥ 2) and positive by Claude, with a positive 1-month return (max 3 names) | – | stop −7%, take-profit +10%, time exit after 5 business days | the 100 most liquid S&P 500 names, IBKR |
| `factor_ucits_proxy` | research only: equal-weight UCITS momentum/value/quality ETFs | quarterly rebalance | – | iShares MSCI World factor ETFs (backtest only) |

Exact rules, parameters and position sizing are in [`config/agents.yaml`](config/agents.yaml) (pre-registration
version 2). That file is committed before any real-data backtest runs. Changing a parameter creates a new trial,
recorded in `reports/trials.csv`, which raises the bar of the Deflated Sharpe Ratio. The paper run always uses the
`main` configuration, never the best-looking variant.

### How orders are generated

- **Indicator signals** (buy/sell) use completed daily bars only, so each agent decides once per day, on the first
  hourly cycle at least 30 minutes after its market opens. Crypto agents decide just after 00:00 UTC.
- **Protective orders** are attached to each entry. Their levels are set from the actual fill price, then:
  - in the paper run, every hourly cycle compares them with the live price while the market is open; a level that
    has been touched becomes a market order and fills at the bid (so a fast move can fill beyond the level, like a
    real stop order);
  - in backtests, each day's open/high/low bar is checked: a gap through a level fills at the open, otherwise at the
    level, and if a bar touches both the stop and the target, the stop is assumed to have come first. Time exits fill
    at the open of the day they fall due (the paper run sells at that day's first open cycle).
  - trailing stops and indicator targets move once a day from the last completed bar, and a stop never moves down.
  - protective orders are checked before anything else in a cycle, so a failed data download or a bad labels file
    can block new entries but never an exit.
- Orders that could not fill because no usable quote was available are retried on the next cycle for up to 6 hours.
  Retried entries still pass the risk filters; a retried exit is dropped once the position is gone.
- Cash instruments (ETFs, stocks, spot crypto) can never be sold short; a stale exit order is rejected.
- Stock splits listed by the data feed are applied to the position, its average price and its stop/target levels.
  If the price history implies a split the feed does not list yet, that holding's mark and stops are frozen for up
  to a day instead of booking a fake loss.

## Costs that are modelled (both in backtests and in the paper run)

Fee schedules live in [`config/venues.yaml`](config/venues.yaml) and were checked against the brokers' pages on 2026-10-10.

- **IBKR Ireland, Xetra (Tiered):** 0.05% with a EUR 1.25 minimum, plus the Xetra exchange fee (EUR 0.90 minimum),
  clearing and regulatory fees. That comes to about EUR 2.18 for any order under roughly EUR 1,800.
- **IBKR, US stocks:** USD 0.0035 per share with a USD 0.35 minimum, plus exchange, clearing, CAT and SEC fees.
  Converting EUR to USD costs 0.03%.
- **IBKR, XSP options:** USD 0.25 to 0.65 per contract (USD 1 minimum per order), plus OCC clearing, the CAT fee and
  a conservative exchange/ORF allowance. Fills cross the full bid-ask spread.
- **Trading 212:** no commission, a 0.15% FX fee and an extra 5 bp execution allowance.
- **Kraken perp margin:** the carry agent's spot coins sit at Bitvavo and do not back the short perp. When the perp
  account goes above 2x, the agent sells spot and buys back perp to return to 1x (paying fees on both). Below 1%
  collateral the position is liquidated, with an assumed 1% fee.
- **Bitvavo spot:** 0.25% taker. **Kraken EEA perps:** 0.05% taker, plus real funding.
- **Every order:** fills at the ask when buying and the bid when selling (or mid ± a fallback half-spread),
  plus slippage. Backtests are also re-run with every cost doubled (`x2`); decisions are identical at every level.

## How the evaluation works

1. **Backtest** (`backtest` workflow). Full history is pulled from Yahoo, the funding venues and point-in-time S&P 500
   membership. Every agent is then run at 0x, 1x and 2x costs, plus its pre-declared robustness variants. Metrics:
   CAGR, Sharpe with a bootstrap 90% CI, Sortino, max drawdown, Calmar, turnover, cost drag, excess return vs the
   benchmark, Probabilistic and Deflated Sharpe Ratio.
2. **Gate**:
   - **FAIL** if the Sharpe ratio at 2x costs is not positive, or the profit disappears once the best calendar year is
     removed.
   - **PASS** needs a Deflated Sharpe Ratio of at least 0.95.
   - Everything else is **WEAK**.

   All agents are paper-traded anyway, with their gate shown next to their results.
3. **Paper month** (`paper` workflow, every hour at :07). Kill switches:
   - a loss of 10–30% from the start (set per agent) flattens the account and halts the agent;
   - a daily loss limit blocks new entries for the rest of the day.

Every ledger is an append-only journal and is re-verified by replay on every load and save.

## The LLM agent without an API bill

1. The `news` workflow (weekdays 12:20 UTC, NYSE trading days only) writes `state/llm/inbox/<date>.json`: headlines
   since the previous inbox for the 100 most liquid S&P 500 names.
2. A scheduled Claude task (weekdays, about an hour later) reads the inbox, labels every headline following
   [`config/llm_prompt.md`](config/llm_prompt.md), checks the file with `python -m quantdesk.cli validate-labels`,
   and commits `state/llm/labels/<date>.json`.
3. The hourly paper cycle trades on the labels with the fixed rules above. No labels, or an invalid file: the agent
   does not open positions that day (its stops and exits keep working) and the dashboard says why.

## Repository layout

```
config/          agents.yaml (pre-registered rules), instruments.yaml, venues.yaml (fees), llm_prompt.md
src/quantdesk/   costs.py, ledger.py, execution.py, portfolio.py, risk.py, context.py (look-ahead guard)
  indicators.py  SMA, EMA, RSI, ATR, Donchian, ROC, MACD
  protect.py     stop-loss / take-profit / trailing-stop / time-exit orders
  agents/        one module per strategy - pure functions of (point-in-time data, ledger) -> orders
  backtest/      engine.py (daily event loop), metrics.py (PSR/DSR, bootstrap), runner.py (gate, trials)
  live/          runner.py (hourly paper cycle), quotes.py (Yahoo / ccxt / option chains)
  data/          Yahoo, ccxt funding, S&P 500 membership, synthetic option model
  llm.py         headline inbox, label validation
  reporting.py   dashboard + backtest HTML, STATUS.md
tests/           unit tests, look-ahead perturbation tests, offline end-to-end paper runs
state/           paper-run ledgers, equity.csv, fills.csv, news inbox/labels, logs (written by the workflows)
reports/         backtest results, trials.csv, STATUS.md
docs/            GitHub Pages site
```

## Running it yourself

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                   # tests (offline)
python -m quantdesk.cli selftest            # quick end-to-end run on synthetic data
python -m quantdesk.cli fetch-history       # needs internet: Yahoo, Kraken, GitHub
python -m quantdesk.cli backtest            # -> reports/backtest/
python -m quantdesk.cli paper --force       # one paper cycle -> state/, docs/
python -m quantdesk.cli news-inbox          # today's headline inbox -> state/llm/inbox/
python -m quantdesk.cli validate-labels     # check today's labels file
```

## GitHub setup (one-off)

1. **Settings → Pages:** deploy from branch `main`, folder `/docs`.
2. The paper run starts at the first hourly cycle after `paper.enabled` is set to `true` in `config/agents.yaml`,
   and ends 31 days later. No secrets are needed.

## Known limitations

- **Fills are simulated against public quotes.** Yahoo quotes are often 15 minutes delayed, and Kraken quotes are
  real-time. This is not a broker paper account; a broker account needs IB Gateway on an always-on machine with a
  daily login.
- **Yahoo bad-print filter.** A Yahoo quote more than 35% (stocks), 20% (ETFs) or 15% (indices) away from the previous
  daily close is ignored until a daily close confirms the move, so a genuine crash of that size is only acted on the
  next day. Kraken crypto quotes are not filtered.
- **Stops are checked hourly, not tick by tick.** GitHub can also delay or skip scheduled runs under load. A price that
  dips through a stop and recovers between two checks is not caught; a stop that is caught can fill well beyond its
  level. Backtests, which see the whole daily range, are the more pessimistic of the two on this point.
- **The `factor_equity` backtest flatters itself.** It tests only the momentum leg, and delisted S&P 500 members are
  mostly missing from Yahoo, so it carries survivorship bias. Coverage is reported in the backtest.
- **`vrp_spreads` backtests use modelled option prices.** These are Black-Scholes on VIX with a fixed skew and spread.
- **Funding history before each venue's data starts is charged at a 10%/yr fallback rate.** The report shows how many
  days that affected.
- **Backtests use total-return (dividend-adjusted) prices** with no withholding tax. The paper run credits real
  dividends net of 15% US withholding, so US-stock backtests are about 0.2%/yr optimistic on that count.
- **`llm_news` cannot be backtested honestly** (no point-in-time news archive, and the model has seen the past). It is a
  forward test only, and it depends on the scheduled labelling task running.
- **Regulation is moving.** ESMA has said crypto perpetuals are probably CFDs, which would cap leverage at 2:1; the
  crypto agents never exceed 1x.

Simulated results. Not investment, tax or legal advice.
