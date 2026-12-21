# The Simulator Audit

**Question:** The strategy made money on paper and lost money live. Was that bad luck, or was the paper simulator wrong?

The simulator was wrong. Measured against the exchange's recorded quotes, its fills were about 2 to 3 cents per contract better than my real fills. That is as large as the whole profit on paper. This document goes through the steps that led there, the cost model I built to replace the simulator, and the test of that cost model against my real fills.

## Result in brief

- The paper fills were too good. Priced at the quote of the same minute plus a margin of 1 cent, a paper fill cost 3.70 cents per contract more than the simulator recorded. My real fills at 1 cent or more cost 1.55 cents more by the same measure.
- The new cost model is close to real fills on average, but not fill by fill. Against 567 real fills its average error is +1.16 cents per contract. 402 of those fills are purchases below 1 cent, which are easy to match. On the other 165 the average error is +1.55 cents, and 112 of them (68%) are within 2 cents.
- At real prices the paper profit is gone. At its own prices the paper book made +2.13 cents per contract after fees. At real quotes it makes -1.41 cents at base pricing and -8.17 cents at conservative pricing (95% interval -10.4 to -5.9).

Every number below is printed by the script named next to it.

## Setup

Two copies of the engine ran on cloud servers with the same model. Engine A traded on paper: it used a fill simulator and no money. Engine B traded real money with small capped stakes, in two periods: from 2026-06-11 to 2026-06-13 (605 fills) and from 2026-06-15 to 2026-06-21 (135 fills). Over both periods it lost about $60 by its own databases (`scripts/diag_today_losses.py`).

The parts are in the order in which I did the work. Parts 1 to 3 are from 2026-06-21. Parts 4 to 6 are from 2026-07-02, after the forward check in [`walk_forward_evaluation.md`](walk_forward_evaluation.md) had ended the live test.

## 1. Live results contradicted the paper results

The audit started with a run of losses. When I began it on 2026-06-21, engine B had traded 9 markets since a fix to its order caps on 2026-06-20, and it had lost $46.43 in them. In 5 of the 9 it had bought NO for less than 35 cents, and all 5 lost. On paper, cheap NO contracts were the best part of the book.

`scripts/diag_today_losses.py` prints these markets one by one. Run on the final database it shows a tenth market and a total of -$54.71, because engine B traded one more market later on 2026-06-21, under the new settings of Part 3. That market lost $8.28.

My first explanation was the spread, which is the cost of buying at the ask and not at the midpoint. I tested it on 133 markets from the prediction log (`scripts/realistic_backtest.py`). Buying at the midpoint gave +7.0 cents per contract and buying at the ask gave +6.5, before fees. So the spread cost only 0.5 cents, and it did not explain the loss. At that point the loss looked like variance.

That reading was misleading. The test used the bid and the ask at the first evaluation of each market, and 133 markets is a small sample.

## 2. A first estimate from the logged asks

Then I compared the paper fills with real asks (`scripts/full_history_realistic.py`). The real ask is logged only for the markets in the prediction log. On those markets the script takes a market's average paper fill price and subtracts the logged ask. It then charges the average gap, per side, to the whole paper history of 2,058 settled markets.

It printed a gap of 6.69 cents per contract on the NO side and 12.24 cents on the YES side, and these totals:

| | Total | Per market |
|---|---|---|
| Paper book | +$5,832.95 | +$2.83 |
| The same book with the gaps charged | -$1,438.03 | -$0.70 (95% interval -2.10 to +0.73) |

This was the first sign that the paper profit was not real. From this script and its NO-only variant in Part 3, I first put the simulator's error at 3 to 12 cents per contract.

These numbers are rough, for two reasons. The script now prints both.

- It books a whole market on the side of its first fill. In 335 of the 2,058 markets the paper engine bought both YES and NO. With every fill booked on its own side, the paper book is +$2,788.95 before fees, and not +$5,832.95.
- The gaps rest on few markets. The NO gap is measured on 178 markets and the YES gap on 3.

So I do not use these totals or these two gaps as results. The replay harness of Part 4 has neither weakness, and Part 6 gives the measurement I rely on.

## 3. What I changed on 2026-06-21

The script of Part 2 showed the YES side losing and the NO side still positive after the gaps. A finer split of the NO side counts only NO fills, so it does not have the booking weakness (`scripts/no_only_range.py`). It covers the 926 markets with a NO fill and charges a NO gap of 3.38 cents.

| NO price | Markets | Win rate | Per market | 95% interval |
|---|---|---|---|---|
| Under 10 cents | 70 | 11% | +$3.45 | -5.7 to +17.7 |
| 10 to 15 cents | 21 | 10% | -$4.07 | -14.3 to +4.3 |
| 15 to 20 cents | 22 | 41% | +$19.63 | -0.7 to +55.1 |
| 20 to 25 cents | 13 | 31% | +$3.60 | -2.7 to +11.7 |
| 25 to 30 cents | 37 | 59% | +$11.35 | -8.2 to +32.2 |
| 30 to 40 cents | 104 | 44% | +$8.66 | -0.2 to +18.3 |
| 40 to 50 cents | 237 | 54% | -$0.52 | -4.5 to +3.6 |
| 50 cents or more | 422 | 70% | +$0.66 | -1.6 to +2.8 |

The largest positive bins are between 15 and 40 cents. These numbers were an estimate and not a proven edge. The bins are small and every interval includes zero. Also the gap is an average, and it was measured with the quote at the first evaluation of a market and not at the time of each fill.

On that basis I made three changes.

- I stopped using engine A's paper results. Its data was backed up.
- I restricted the live configuration to buying NO between 15 and 40 cents (`_no_band_blocks()` in `src/strategies/v12_model.py`, with the settings `LIVE_NO_PRICE_FLOOR_C` and `LIVE_NO_PRICE_CEIL_C`). Engine B traded one market under these settings, the loss of $8.28 in Part 1, and then I paused it.
- I kept the cap per market. Sizing a bet in proportion to the perceived edge would have made the losses bigger, because the perceived edge was largest exactly where the model was most wrong.

The forward check in [`walk_forward_evaluation.md`](walk_forward_evaluation.md) later tested the band from 15 to 40 cents at real prices, and it did not hold.

## 4. The replay harness

On 2026-07-02 I replaced the simulator with a replay harness (`scripts/harness.py`). It has no fill simulator. Every trade is priced from Kalshi's real quotes, which I hold per minute.

- Buying NO costs 100 minus the YES bid. Buying YES costs the YES ask.
- **Base pricing** uses the quote at the close of the minute. **Conservative pricing** uses the worse of the quotes at the open and at the close of the minute.
- A haircut of 1 cent is added to every fill as a margin for slippage.
- The taker fee is charged: `0.07 * P * (1 - P)` dollars per contract, rounded up to the cent, where P is the price in dollars. On my real fills the fee was not rounded to the cent, so the harness charges slightly more than Kalshi did.
- The trade is held to settlement and graded on the recorded outcome.
- A minute with an empty book gives no fill. For this the harness takes the worse bid and the worse ask of the minute's open and close. The book counts as empty when that YES bid is 1 cent or less and that YES ask is 99 cents or more.

The recorded outcome is not the exchange's result, which the engine did not read. It recorded YES as the winner when the last traded price that it had for the market was 50 cents or more. On 2026-12-18 I compared the 2,481 recorded outcomes with the results that Kalshi publishes (`scripts/check_recorded_outcomes.py`): 2,460 agree and 21 do not. The 21 markets hold 57 of the 10,525 paper fills and none of the real fills. None of the 21 is in the forward check, and one is among the 684 test markets of the walk-forward test. The numbers in this document use the recorded outcomes.

Before using the harness I tested it against reality. It replays recorded fills and compares its own price with the recorded price (`python3 scripts/harness.py acceptance`). The error below is the harness price minus the recorded price. A positive error means that the harness charges more than the fill cost.

## 5. The harness against my real fills

Engine B made 605 real buy fills in its first live period, in 32 markets. 567 of them, in 31 markets, have a quote candle at the time of the fill. The 135 fills of the second period have no candles, so they cannot be used.

The 567 fills are of two kinds. 402 are purchases below 1 cent, made in the last two minutes of four markets. Most of them come from one fault on 2026-06-12, when the strategy repeated the same order on every update of the order book. The fix is described in `src/strategies/v12_model.py`. The fills table stores whole cents, so they are recorded at 0 cents, and at base pricing the harness prices every one of them at 1 cent. They say little about the cost model. The other 165 fills are at 1 to 84 cents, and they are the real test.

| Fills | Number | Average error | Median error | Within 1 cent | Within 2 cents | Harness cheaper than the real fill |
|---|---|---|---|---|---|---|
| All | 567 | +1.16 cents | +1 cent | 496 (87%) | 514 (91%) | 53 |
| Below 1 cent | 402 | +1.00 cents | +1 cent | 402 | 402 | 0 |
| 1 cent or more | 165 | +1.55 cents | +1 cent | 94 (57%) | 112 (68%) | 53 |
| of these, YES at 1 to 25 cents | 93 | +0.15 cents | 0 cents | 81 (87%) | 92 (99%) | 30 |
| of these, NO at 22 to 84 cents | 72 | +3.35 cents | +2 cents | 13 (18%) | 20 (28%) | 23 |

This table is at base pricing. At conservative pricing the average error is +3.05 cents on all 567 fills and +7.01 cents on the 165 fills at 1 cent or more. Even then the harness is cheaper than the real fill in 12 fills.

What I read from it:

- On average, base pricing is close. It charges 1.2 to 1.6 cents more than a real fill cost, and 1 cent of that is the margin.
- Fill by fill it is not exact. On the NO fills, which are at ordinary prices, the error runs from -17 to +43 cents, and only 20 of the 72 are within 2 cents. The quotes are per minute, and these prices move a lot inside a minute.
- Conservative pricing is harsh. At ordinary prices it charges about 7 cents more than a real fill cost.
- The sample is small. It is 165 fills in 29 markets, over three days.

So the harness is good enough to price a strategy on average, and it errs on the expensive side. It is not a fill-by-fill simulator.

## 6. The harness against the paper fills

The same replay on the paper fills measures the simulator. Engine A made 10,525 paper buy fills. 5,232 of them have a quote and a settlement. 4,182 have no candle, so they cannot be checked. 1,104 are in a minute that counts as empty by the rule of Part 4, so the harness gives no price. For 118 of them the book is empty at the close of the minute. For nearly all of the others it is empty at the open of the minute and has quotes at the close.

On the 5,232 fills, the harness price is higher than the recorded paper price by 3.70 cents on average at base pricing, and by 10.04 cents at conservative pricing.

My real fills at 1 cent or more are 1.55 and 7.01 cents below the harness price by the same two measures (Part 5). So the paper fills were about 2 to 3 cents per contract better than real fills: 3.70 against 1.55 at base pricing, and 10.04 against 7.01 at conservative pricing. The comparison is not precise, because the real fills are few and from three days.

At base pricing the gap is in the simulator's taker fills. They were 4.93 cents cheaper than the harness price, where its resting orders were 0.70 cents cheaper. The simulator fills a taker order against its own copy of the order book, which it builds from the exchange's feed (`src/paper_trade/fill_model.py`). So that copy seems to have shown better prices than the exchange's record. I did not trace the fault inside the simulator. I replaced it.

Value per contract in cents, after fees, by side:

| Side | Fills | At the recorded paper price | At base pricing | At conservative pricing |
|---|---|---|---|---|
| NO | 1,480 | +8.27 | +2.03 | -3.03 |
| YES | 3,752 | -0.78 | -3.41 | -10.24 |

Per market, over 1,364 markets:

| Pricing | Value per contract | 95% interval |
|---|---|---|
| The recorded paper price | +2.13 cents | -0.2 to +4.4 |
| Base | -1.41 cents | -3.6 to +0.8 |
| Conservative | -8.17 cents | -10.4 to -5.9 |

So the profit on paper was about 2 cents per contract, and its interval already reached zero. The simulator's error was at least as large. At real quotes nothing is left.

### The rule for using the harness

A strategy is good enough to trade only if its interval per market is above zero at conservative pricing. Base pricing is reported for context. A result that is positive at base pricing and negative at conservative pricing is a gray zone. It means more data or a shadow test, and never a deployment.

## 7. What I take from it

The edge on paper was a few cents, and at that size the fill model mattered more than the prediction model. I should have made the simulator reproduce real fills before I believed its results.

I also judged on too little. 9 markets say almost nothing, and a result needs 100 markets or more. And most of my real fills were below 1 cent, where any cost model looks exact, so the test of the cost model rests on the 165 fills at ordinary prices.
