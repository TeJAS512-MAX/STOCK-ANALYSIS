# Swing AI validation — 2026-12-20

## Decision

**Not ready for investment or live orders.** Keep `paper_ready`, `live_capital_ready`, and `live_trading_enabled` false. The refreshed candidate is negative after estimated trading costs, fails the untouched-holdout checks, and fails Monte Carlo stress. No stock or share quantity from this model is endorsed as an investment recommendation.

## Data and evaluation

- Source: Upstox V3 daily OHLCV candles, fetched with the user's configured credential for private research.
- Refreshed coverage: 68 instruments, 165,726 daily records, 2016-12-22 through 2026-12-18; no instrument fetch failures.
- The 15-session labeled panel contains 125,452 samples across 62 point-in-time eligible symbols. Its latest label date is 2026-11-27 because each label needs 15 later sessions to calculate the outcome.
- Evaluation used the existing calendar-locked holdout beginning 2026-01-01, with CNC fees/slippage included. This holdout is now viewed and must not be reused to select more variants.

## Results

| Metric | Refreshed run | Gate |
| --- | ---: | --- |
| Combined OOS net P&L | **−₹1,766.81** | Fail: must be positive |
| Combined OOS profit factor | **0.33** | Fail: minimum 1.25 |
| Evaluation folds profitable | **1 of 6** | Fail |
| Deflated Sharpe ratio / probability | **−21.134 / 0.0** | Fail |
| Blind-holdout mean net P&L at ₹50,000 | **−₹140.64** | Fail |
| Difference vs NIFTY 50 benchmark | **−₹34,690.93** | Fail |
| Monte Carlo stress gate | **Rejected** | Fail |

On the full OOS stress sample, only 22.86% of simulated horizons were profitable and median terminal return was −1.97%. The blind-holdout stress sample also failed (26.76% profitable horizons; median −1.59%). These results are research evidence, not a forecast of future returns.

## Execution-parity follow-up

The refreshed run above remains negative and is not evidence of profitability. A code audit found that the runtime bot had different stops and opening-gap rules from the research simulator. The follow-up now puts both paths on the versioned experiment settings: a −7.5% protective stop, a +5.5% trailing arm with a +2.2% lock, and a directional opening-gap range of −4% to +2%. The simulator and runtime share the same gap predicate, and the runtime position-sizing and regime-throttle behavior follows the model configuration and the research allocation.

The change increments the model/experiment schema. Any report trained under the old execution assumptions is now `stale_validation` and cannot authorize live orders. When the OOS gate fails, the autonomous cycle is allowed to gather prospective evidence only through the simulated `PaperBroker`; non-paper brokers remain blocked. This forward-paper mode is for evaluation, not a claim that the strategy is profitable or ready for capital.

Because validation failed, the current correct output is **paper-only / no endorsed stock picks**. Do not interpret a ranked candidate or calculated quantity as permission to invest.

## Next valid test

Do not retrain repeatedly against the 2026 holdout. Freeze the current candidate for prospective paper-only observation after the last completed data date, record every proposed entry/quantity/exit and realistic fees/slippage, and evaluate that future period as a new untouched holdout. Reopen live-readiness only after the existing OOS, cost-adjusted, DSR, and stress gates pass on genuinely unseen data.

The raw candle cache and generated model artifacts remain local and are not committed to GitHub. Upstox documents historical V3 candles for research use and limits stored market data to private use; do not publish or serve this data to other users: [Historical Candle Data V3](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/), [Upstox API Usage Policy](https://upstox.com/developer/api-documentation/api-usage-policy/).
