# Paper forecast comparison

The research panel has no order authority. The paper coordinator reads the matched sequence forecasts separately. A background worker checks
for updated data every five minutes in paper mode. It publishes the latest
complete dated output atomically. When a matching archived champion forecast
exists it is labeled as archived. Missing or incompatible champion artifacts
leave the champion field unavailable. Trading policy and order decisions
remain separate from this research.

## Reproduce the study

From the backend directory with its requirements installed, run
`python -m scripts.train_paper_challenger`. This reads the cached Upstox
daily universe and atomically replaces `data/paper_multihorizon.joblib`.
Every training run creates a new version and starts a new evidence history.
The running service picks up a replacement on a subsequent paper review.
The training script uses fixed calendar years. Advance the evaluation windows
deliberately for later studies.

The light gradient boosting and CatBoost regressors and the temporal CNN
predict next-open to horizon-close returns. The CNN uses twelve observations
of price returns, gap, volume ratio and market return. Fold training excludes
every label that finishes in the test year. Annual 2023–2025 predictions
fit separate market regime offsets, error-based weights and logistic
probability calibrators. The 2026 test excludes labels crossing year-end.
A probability refers to a positive return after modeled delivery costs
at a fixed ₹10,000 reference size. Actual funded amounts and costs can differ.

The daily universe is a cached snapshot. Its historical composition may have
survivorship bias. The test measures forecast behavior, not executable account
returns. It contains overlapping labels for accuracy, error and Brier scores.
The comparison separately samples five equal-weight names every 15 sessions,
using the same modeled costs for each side. The historical baseline refits
the swing model family. Forward observations use the actual champion forecasts.
The displayed contextual rank is separate from this price-only study because
as-of news, institutional and fundamental histories are incomplete.

## Inspect the running system

Open Specialist review on the dashboard or trading bot page, then Compare forecasts. The
read-only API is `GET /api/v1/bot/paper-comparison`. A status of ok includes
per-symbol component forecasts, context, regime, weights and the validation
and forward evidence. Missing context contributes no vote.

The first successful complete paired scan for a session is stored under
`data/paper_comparisons/<version>/<champion digest>/`. Future daily bars
resolve the observations after the corresponding horizon. Observations whose
entry open was already past when recorded are excluded. Winning and losing
entries, missed gains and avoided losses are reference-horizon comparisons
against paper ledger entry dates, not realized broker P&L. All matured
forecasts inform bounded model weights by regime. Context weights reflect
correlations with matured returns. These updates cannot change champion orders.

Eligibility requires a positive net mean and superior mean and mean divided
by standard deviation after costs in both the historical study and at least
ten non-overlapping forward periods. A failed historical gate stays blocked
until a new version passes an independent evaluation. No automatic promotion
or live trading is enabled by this study.


## Sequence models and historical evidence

Run `python -m scripts.train_sequence_research` after training the main
challenger, then `python -m intelligence.neural_review` to refresh immediately.
The sequence study trains a 16-unit LSTM and a two-head Transformer on every
fourth training date across symbols. Each uses 12 sessions of returns,
relative volume, opening gaps and market returns. All training outcomes
end before 2026. The models and a fixed 80/10/10 blend are compared with
the original challenger on the same test observations. Their 15-session outputs act as conservative paper entry filters. The historical split has been
inspected repeatedly, so use prospective evidence before model selection.

The read-only endpoint `GET /api/v1/bot/sequence-study` includes all
horizons, component metrics, matching dates and local news citations.
The evidence summary uses a deterministic template. Matches use the
same symbol, standardized momentum, volatility and relative volume.
Their 15-session outcomes must precede the query window. Match outcomes
do not overlap each other. News must be non-simulated with both publication
and retrieval at or before the signal close. No external LLM receives
portfolio information. The first forecasts are logged by model digest under
`data/sequence_observations`. The two sequence models cannot self-promote.


## Paper order integration

The paper engine reviews every ranked equity in the NSE swing screener before
selecting entries. For the archived schema-9 model it recognizes one specific
model/report pair by digest, training date, generation time and feature list.
This paper-only compatibility path cannot certify a live model. New model
pairs continue to require matching run IDs. Trading decisions use a fresh
screener evaluation. Archived panel decisions never authorize an order.

The LSTM and Transformer must match the screener close and symbol. Each
negative 15-session prediction discounts the positive trend component by
15 percent of its original value. Two negative votes block the entry.
Missing or invalid forecasts block new buys. The 1, 5 and 10-session outputs
are informational. The paper threshold is 0.20 with a confidence floor of
0.70. The screener, risk, allocation, execution costs, news and verified
order book checks can all reject a candidate. News is refreshed for the
final decision. These rules are experimental and do not establish profitability.

Only open, quantity-matched swing positions can trigger automatic exits.
Trailing stops, protective stops and the holding limit are evaluated before
new entries. Neural disagreement does not force an early sale. Manual holdings
remain in account-wide risk checks and cannot be re-bought by the coordinator.
The portfolio summary and the strategy allocation therefore differ.

Use the last_paper_scan field of GET /api/v1/bot/status for per-symbol
neural votes, decisions and holding classifications. A preview cannot place
orders. Individual candidate approvals are not recorded fills. Check
last_review and the broker fill ledger for execution.
