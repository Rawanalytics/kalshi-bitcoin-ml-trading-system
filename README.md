# Kalshi Bitcoin ML Trading System

**Research question:** Can a machine-learning model estimate the probabilities of Kalshi's 15-minute Bitcoin contracts better than the market prices them, after the spread and the fees?

The answer I found is no. I built a trading system for these contracts and ran it first on paper and then with real money at small capped stakes. The paper results showed a profit, and live trading disagreed. I traced the gap to the paper simulator, rebuilt the evaluation on real quoted prices, and found no edge after costs. So I shut the system down under a stopping rule that I had written before the final test.

The two write-ups behind the results are [`docs/simulator_audit.md`](docs/simulator_audit.md) and [`docs/walk_forward_evaluation.md`](docs/walk_forward_evaluation.md).

## The contracts

Kalshi's `KXBTC15M` contracts pay $1 if Bitcoin finishes a 15-minute window above a strike. The price in cents is the market's implied probability.

A second goal was to practice the methods of López de Prado's *Advances in Financial Machine Learning* on a live problem with strict risk limits.

## The system

The system covers every step from the data to the order. Two copies of the engine ran 24 hours a day on cloud servers, one on paper and one with real money. The first market data was collected on 2026-04-02 and the shutdown was on 2026-07-02. The paper engine made 10,525 fills. The real-money engine made 740 fills in two periods in June 2026.

1. Two WebSocket feeds bring in the data: every BTC-USD trade from Coinbase, and the order book from Kalshi.
2. The trades are stored and built into dollar bars. The features are computed from the bars and from the state of the market.
3. A LightGBM model with a calibrator turns the features into a probability. Comparing it with the market's price gives the signals.
4. A signal passes the risk controls and goes to one of two executors: the paper executor, which is a fill simulator, or the live executor, which uses Kalshi's REST API.
5. A reconciliation loop, circuit breakers and Telegram alerts run beside this. Ticks and candles are stored in parquet files and SQLite.

| Module | What it holds |
|---|---|
| `src/data/` | WebSocket consumers, the chunked parquet tick store, dollar bars |
| `src/features/` | The features |
| `src/strategies/v12_model.py` | Live scoring and the trading filters |
| `src/risk/` | Circuit breakers, bet sizing |
| `src/execution/`, `src/kalshi_client/` | The life cycle of an order, including the move to version 2 of Kalshi's API |
| `src/paper_trade/engine.py` | The event loop |

## Data

**Coinbase.** The Advanced Trade `market_trades` WebSocket delivers every BTC-USD trade. The trades go into a chunked parquet store that survives a crash (`src/data/tick_store.py`). From there they are built into dollar bars, which are bars of equal traded value (`src/data/bars.py`).

**Kalshi.** The order book WebSocket gives the live quotes. Per-minute market candles, with open, high, low, close, bid and ask, are used for evaluation. Settlements are recorded in SQLite.

## Features

The model has 64 features:

- log returns, realized volatility, z-scores and a volume ratio from the dollar bars
- regime features: the drift of the last 1 and 4 hours, the range of the last 24 hours, a volatility regime and the trading session
- the hour of the day and the minutes to settlement
- a fractionally differentiated price and the time since the last CUSUM event
- BTC returns over 30 to 300 seconds, the change of the Kalshi price, and the gap between the two
- returns on Binance.US and their divergence from Coinbase
- large trades and signed volume in Kalshi's trade feed
- moneyness: the distance to the strike scaled by volatility, which is the d1 term of Black-Scholes
- settlement history: the streak and the recent rate of NO outcomes
- 8 order book features (`ob_*`)

The 8 order book features were missing values in training and were not computed live. This is a limitation of the project.

## Model

The model is a LightGBM binary classifier that estimates the probability that NO wins. The label is whether NO won at settlement. The triple-barrier method is used in the backtests as the exit rule, not as the label. Model selection used purged k-fold cross-validation with 5 folds and an embargo of 60 minutes. In development the model's AUC was about 0.70.

The probabilities are calibrated after the fit with Platt scaling, a sigmoid. The calibrator was fitted on the model's predictions for its own training data, so it is fitted in sample (`scripts/fit_v12_calibrator.py` gives the reasons). From 2026-06-18 a prediction logger was on, so calibration could be checked on new data with the Brier score, the expected calibration error and reliability tables (`scripts/drift_check_forward.py`). The model has a known bias: at the first evaluation of a market it predicts NO too often. The numbers are in [`docs/walk_forward_evaluation.md`](docs/walk_forward_evaluation.md).

## Execution and risk controls

The live executor uses version 2 of Kalshi's order API. Orders are good-till-cancelled limit orders, with an expiry as a backstop. A reconciliation loop compares the system's positions with the exchange's, and it halts trading automatically if they diverge.

The circuit breakers are caps per order and per market, halts on the realized loss of the day and of the week, a cap on gross exposure, and a manual kill switch. Bet sizing is fractional Kelly under the cap per market.

The two loss halts did not work as intended at the start of live trading. Each one stops trading when the money lost on settled trades passes a limit, one for the day and one for the week. The limit is a percentage of the account balance. The paper engine makes simulated trades only, so no real money is at risk in it. For the paper engine I set the limits very loose on purpose, at 100% of the balance for the day and 150% for the week, so that a halt never interrupted the collection of data. When real-money trading started on 2026-06-11, the real-money engine still had these loose values, and the balance they were computed from was a default of $100. So a halt needed a loss of $100 in a day or $150 in a week, and in practice the halts could not trigger. A setting that gives the real-money engine its own, tighter limits was added on 2026-06-12. Until a second fix on 2026-06-17 the limits were still computed from that default and not from the real balance, so the daily loss limit was about five times too loose. From 2026-06-20 the limits were computed from the live balance (`src/risk/circuit_breaker.py`).

## The simulator audit

Live P&L disagreed with paper P&L. I first read it as variance. The audit (`scripts/harness.py acceptance`) takes each recorded fill, simulated or real, looks up the real quote on the same market at the same minute, and compares the two prices directly. Of the 740 real fills, 567 fills in 31 markets have a recorded quote at the minute of the fill, so the audit can use them. 402 of them are purchases below 1 cent, which any cost model matches easily. So the real test is on the other 165 fills, at 1 to 84 cents.

The simulator filled orders against its own copy of the order book, and its fills came out too cheap. Priced at the exchange's recorded quote of the same minute plus a margin of 1 cent, a paper fill cost 3.70 cents per contract more than the simulator had recorded. My real fills at 1 cent or more cost 1.55 cents more by the same measure. So the paper fills were about 2 to 3 cents per contract too good.

That is the size of the whole profit on paper. At its own prices the paper book made +2.13 cents per contract after fees, with a 95% interval of -0.2 to +4.4. At real quotes it makes -1.41 cents at base pricing, which uses the quote at the close of the fill's minute, and -8.17 cents at conservative pricing, which uses the worse quote of that minute. So the paper results could not be trusted.

The corrected transaction cost model charges the real quoted ask, the fees and a margin of 1 cent. On average it is close to real execution prices: its average error is +1.16 cents against all 567 of these fills, and +1.55 cents against the 165 real fills at 1 cent or more. A positive error means that the model charges more than the fill really cost. It is not exact fill by fill. 112 of the 165 fills (68%) are within 2 cents, and the model was cheaper than the real fill in 53 of them.

## The walk-forward evaluation

The final evaluation is `scripts/gate_experiment.py`. It fits a new model on all data before a date, tests it on the following unseen days, and rolls forward. The data set has 1,369 markets and about 20,000 rows of one market and one minute with an executable quote. There are 5 folds. 684 of the markets are in the test windows, and the others are used for training only.

The walk-forward models were graded at the corrected prices. Out of sample, the model's AUC was 0.58 against 0.63 for the market price itself, and the market price predicted better than the model in 4 of the 5 folds. The 684 out-of-sample trades averaged +0.4 cents per contract, with a bootstrap 95% confidence interval of -3.2 to +4.0.

Live trading covered a much smaller number of markets, with small capped stakes.

## Result

**The model had no signal beyond the market price after transaction costs.** Under the stopping rule I ended the deployment. Total live losses over the whole project were under $100.

The rule had two parts. Pass meant that the model beats the market price's AUC on the forward folds, and that the trades have a positive expected value with a confidence interval above zero, consistently across the folds. Anything else meant stop, with no more complex model tried in order to force a pass.

## Limitations

- Kalshi's quote history is per minute, and real quotes change in under a second. The harness makes up for this with conservative pricing inside the minute. It was checked against real fills, but only 165 of them are at ordinary prices.
- The order book features were missing in training and live.
- The evaluation window is about 3 weeks of dense coverage, in May and June 2026. Regimes change.
- The live samples are small. The conclusions rest on the walk-forward evaluation together with the live confirmation, and not on live volume alone.

## Repository

```
src/        the system: data, features, labels, models, strategies, risk, execution,
            kalshi_client, paper_trade, storage, notifications, backtest, validation
            (live and monitoring are empty)
scripts/    research and operations: harness.py, gate_experiment.py, drift_check_forward.py,
            the training scripts (train_mispricing_v1 to v12) and the evaluation scripts
docs/       the two write-ups: simulator_audit.md and walk_forward_evaluation.md
tests/      unit tests
```

## Installation and tests

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml,storage]"
cp .env.example .env        # fill in your own Kalshi keys; the demo environment is recommended
pytest tests/
```

**Test status:** 91 tests pass and 11 fail. The 11 failures are in tests that I did not update when the code changed:

- 3 in `tests/test_fill_model.py`. The tests expect the fee of each contract rounded up to the cent. The paper simulator charges the fee without rounding. The fees on my real fills were not rounded to the cent either, so on this point the simulator is right and these tests are out of date.
- 7 in `tests/test_bankroll_manager.py`. The tests were written for the first bankroll manager, which read a `cycle_summary` table. The current one reads the settlements.
- 1 in `tests/test_circuit_breaker.py`. The test looks for an audit event named `halt`. The code writes `halt_start` and `halt_resolve`.

`tests/test_live_executor.py` is a script, and pytest does not collect it. Run with `python3 tests/test_live_executor.py`, 15 of its 26 checks pass. The other 11 use a fake of version 1 of Kalshi's order API, and the executor now reads the responses of version 2.

How to run the two main parts:

- **Research pipeline.** It needs the historical data (see below). `scripts/harness.py acceptance` is the audit of the fill model, and `scripts/gate_experiment.py` is the walk-forward evaluation.
- **Live or paper engine.** `scripts/run_paper_trade.py`. It needs a trained model file, which is not in the repository. Do not run it live without reading the risk controls in `src/risk/` first.

## Data availability

The raw data are not in this repository: the tick stores, the quote candles, and the databases of fills and settlements. They are large, and they hold account information. The analysis scripts refer to the paths where they expect the data, under `data/`. So a full reproduction needs the market data to be collected again with the collectors in this repository (`src/data/`, `scripts/backfill_*.py`) and your own Kalshi credentials.

The two documents in `docs/` give every number behind the results and name the script that prints it.
