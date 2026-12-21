# The Forward Check and the Walk-Forward Evaluation

**Question:** At real prices, does the model know anything that the market price does not?

No. Two tests on 2026-07-02 gave the same answer. I parked the project under a rule that I had written before the second test.

## Result in brief

- The deployed model had no skill on new data. On 582 markets after its training period its AUC was 0.500, against 0.570 for the market price.
- A freshly retrained model had some skill, but less than the price. In the walk-forward test the model's AUC averaged 0.58 over 5 folds, against 0.63 for the market price. The price was better in 4 of the 5 folds.
- The trades did not make money after costs. The 684 out-of-sample trades averaged +0.39 cents per contract, with a 95% interval of -3.2 to +4.0. The sign changed from fold to fold.
- Both criteria of the rule failed, so I stopped.

The script that prints each number is named next to it. The cost model is the one tested in [`simulator_audit.md`](simulator_audit.md).

## 1. The forward check of the deployed model

After the simulator audit, one configuration still looked positive at estimated real prices: buying NO between 15 and 40 cents. On 2026-07-02 I restarted the live engine for a small test of it, with a balance of $43.84. While it waited for trades, I checked the deployed model on data from after its training (`scripts/drift_check_forward.py`).

### Data

The paper engine logged one prediction for every market, at the market's first evaluation and before any trading filter. So the log itself is not selected by the strategy. The outcomes are selected: the engine recorded an outcome only for markets in which it had a fill. Of 910 logged markets, 582 have a recorded outcome, from 2026-06-18 to 2026-06-28. So this check covers the markets that the paper engine traded. The model was trained on data from about May, so all 582 markets are after training.

The check has no fill simulator. The prices are the real logged quotes. A NO trade is charged the real ask, which is 100 minus the YES bid, plus the taker fee.

The engine did not read the exchange's result. It recorded YES as the winner when the last traded price that it had for the market was 50 cents or more. On 2026-12-18 I compared the 2,481 recorded outcomes with the results that Kalshi publishes (`scripts/check_recorded_outcomes.py`): 2,460 agree and 21 do not. In all 21 the engine's price file for the market ends before the close. None of the 21 is in the forward check, and one is among the 684 test markets of the walk-forward test. The numbers in this document use the recorded outcomes.

### The model against the market price

| | Model | Market price |
|---|---|---|
| AUC (95% interval) | 0.500 (0.453 to 0.545) | 0.570 (0.521 to 0.617) |
| Brier score | 0.315 | 0.248 |
| Calibration error, 10 bins | 0.254 | 0.057 |
| Mean probability of NO | 0.696 | 0.469 |

NO won in 44.2% of the 582 markets. An AUC of 0.5 is a coin flip. On the May data that the model was trained on, the AUC at the first evaluation of each market was about 0.78. That figure is in sample.

The model predicts NO far too often: 0.696 on average against 44.2% in the outcomes. This bias at the first evaluation was known. Before, the model's skill made up for it. Now there was no skill left.

### The model's disagreement with the market

The strategy bets when the model disagrees with the price. So I split the 435 fired NO signals into thirds by the size of the gap between the model and the market.

| Gap between model and market | Signals | NO won |
|---|---|---|
| Small | 145 | 51.0% |
| Middle | 145 | 45.5% |
| Big | 145 | 37.2% |

The bigger the disagreement, the more often the model was wrong. So the outcomes follow the market's price and not the model.

### The live configuration

These are the signals to buy NO with an ask between 15 and 40 cents, with the taker fee charged.

| | Trades | Value per contract | Win rate |
|---|---|---|---|
| All | 105 | -4.22 cents (95% interval -12.5 to +4.8) | 31% |
| First half, 2026-06-18 to 2026-06-23 | 52 | +5.04 cents | 40% |
| Second half, 2026-06-23 to 2026-06-28 | 53 | -13.30 cents | 23% |

The average ask was 33.7 cents, so breaking even needs a win rate of about 36%.

### Caveats

- The predictions are from the first evaluation of each market. That is when the model has the fewest features: 33 or 34 of its 64, where the May reference had 43. This makes the AUC hard to compare with the 0.78 of May. It does not explain the pattern in the table of the gap, because every row is missing the same features. It also does not explain the result of the live configuration, because those are the moments at which the strategy really trades.
- The interval of the live configuration still reaches +4.8 cents, and the second half has only 53 trades.
- The quotes are from the paper engine's feed and not from the live engine's. It is the same exchange.

### Decision

The rule for the live test was set before it started: judge over 50 to 100 settled markets, scale up if the result is clearly positive, stop if it is flat or negative. The forward sample already had 105 trades of the exact configuration at real prices. It read flat to negative, and clearly negative in the most recent days. The model behind it showed no skill. Running the live engine for 2 to 4 weeks would have measured the same thing again with real money, at about $1.75 per market.

So I stopped the live test the same morning. It had made no fills, and the balance was still $43.84.

## 2. The walk-forward evaluation

The forward check tested the model as it was trained in May. One question was left: would the same kind of model work if it were retrained on recent data?

### The rule

- **Pass:** the model beats the market price's AUC on the forward folds, and the fired trades have an expected value whose interval per market is above zero at conservative pricing, consistently across the folds and not in one lucky fold.
- **Fail:** anything else. Then the project is parked, and no more complex model is tried in order to force a pass.

The script prints the pass rule at the end of its output. It prices the trades at base pricing, which is the easier bar, and the test failed there.

### The test

The script is `scripts/gate_experiment.py`.

- **Rows.** One row per market and minute with an executable quote: 20,096 rows in 1,369 markets, on 22 days from 2026-05-21 to 2026-06-14. Only markets with a recorded outcome are in the data set, so these are markets in which an engine had a fill.
- **Features.** 30 features. The bar features come from the deployed model's own pipeline: dollar bars built from the ticks, then returns, volatility, z-scores, a volume ratio, the time of day and regime features. The others describe the market: the move since the open, moneyness, the minutes to the close, the mid price, the spread, the market's implied probability and two features of the settlement history.
- **Label.** Whether NO won.
- **Folds.** The first 7 days are used for training only. After that a fold starts every third day that has markets, which gives 5 folds. For each fold a new LightGBM model is fit on all rows of markets that closed more than 1 hour before the fold starts, and it predicts the next 3 days.
- **AUC.** One row per market, the first one with at least 12 minutes to the close. The model's probability is compared with the probability implied by the market's mid price.
- **Trades.** At most one per market, at the first minute where the model's probability differs from the market's by more than 0.05. The model buys NO if its probability of NO is the higher one, and YES otherwise. The price is the base pricing of the harness: the quote at the close of the minute, plus 1 cent, plus the taker fee.

Of the 1,369 markets, 626 are in the first 7 days and are used for training only. 684 are in the five test windows. The other 59 are on 2026-06-07 and 2026-06-08, between two test windows, and are used for training the last two folds only. So the out-of-sample results below are on 684 markets.

### Criterion 1: the model against the market price

| Fold | Test days | Test markets | Model AUC | Market price AUC |
|---|---|---|---|---|
| 1 | 2026-05-28 to 2026-05-30 | 194 | 0.593 | 0.606 |
| 2 | 2026-05-31 to 2026-06-02 | 184 | 0.590 | 0.726 |
| 3 | 2026-06-03 to 2026-06-05 | 36 | 0.572 | 0.553 |
| 4 | 2026-06-09 to 2026-06-11 | 160 | 0.564 | 0.580 |
| 5 | 2026-06-12 to 2026-06-14 | 110 | 0.589 | 0.690 |
| Average | | | 0.58 | 0.63 |

This criterion failed. The model wins 1 of the 5 folds, and that fold has only 36 markets. A freshly trained model has real skill, with an AUC of about 0.58, but the price has more. The AUC uses the 673 test markets that have a row with at least 12 minutes to the close.

### Criterion 2: the trades

| Fold | Trades | Value per contract |
|---|---|---|
| 1 | 194 | -4.19 cents |
| 2 | 184 | -0.29 cents |
| 3 | 36 | -3.67 cents |
| 4 | 160 | +2.94 cents |
| 5 | 110 | +7.22 cents |
| All | 684 | +0.39 cents (95% interval -3.2 to +4.0) |

This one failed too. The interval includes zero and the sign changes from fold to fold. Every test market fired one trade: 419 bought NO and 265 bought YES. The win rate was 55%, which is about what the spread and the fees take away.

A bigger gap does not change the result. 513 of the 684 trades had a gap above 0.10 at the time of the trade, and they averaged +0.10 cents (-4.1 to +4.3). 388 had a gap above 0.15, and they averaged +1.70 cents (-3.2 to +6.3).

These trades use base pricing. In the audit, conservative pricing was about 5 to 6 cents more expensive than base pricing at ordinary prices (7.01 against 1.55 cents on my real fills, and 10.04 against 3.70 cents on the paper fills). So at conservative pricing the result would be clearly lower.

### A check of the setup

The AUC of the market price depends on the minutes left to the close.

| Minutes to the close | 12 or more | 9 to 12 | 6 to 9 | 3 to 6 | 1 to 3 |
|---|---|---|---|---|---|
| Market price AUC | 0.701 | 0.802 | 0.874 | 0.943 | 0.996 |

It rises smoothly as the close gets nearer, which is what a correct setup should show.

### The two positive folds at the end

They do not change the verdict. The most recent data I hold is the forward check of Part 1, from 2026-06-18 to 2026-06-28, and it is clearly negative. Also the rule asks for consistency across the folds, exactly so that I could not pick folds after seeing the results.

## 3. Conclusion

The market prices these contracts to within transaction costs of everything this set of features knows. So there was no edge left to collect. Under the rule I parked the project and did not go back to more complex models. Meta-labeling and a regime filter had been tried earlier in the project (`scripts/train_meta_*.py`, `scripts/test_regime_filter.py`) and are not part of the final system.

What would reopen it:

- Evidence of a new mispricing, from running the same test on a new window of data.
- New information that the price does not have, such as tick-level order book data from Kalshi. For an early pilot I recorded about 20 hours of it (`src/kalshi_client/recorder.py`). A real test would need weeks.
- A different market with more retail flow.

## 4. Limits

- Kalshi's quote history is per minute. Features that need a finer scale cannot be tested on history.
- The windows are short. The walk-forward data cover 2026-05-21 to 2026-06-14, and the forward check covers 10 more days. Regimes change.
- The out-of-sample part of the walk-forward test is 684 markets, and one of the five folds has only 36.
- The model in the walk-forward test sees the market's own price as a feature. Even so it ranked the markets worse than the price alone.
