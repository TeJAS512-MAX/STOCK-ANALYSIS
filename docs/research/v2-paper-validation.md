# V2 real-time paper validation

This branch supports simulated NSE equity orders with polled Upstox quotes. It has no verified broker transport. Keep real funds separate. The live adapter blocks both buys and sells while readiness is false. Never rely on this process to close an actual holding.

## Prepare a clean paper instance

1. Use an isolated data directory or a clean instance with one backend worker. Existing runtime state can restart a previous paper loop. Keep historical records separately. Never load untrusted model files.
2. Set `LIVE_TRADING_ENABLED=false` and `API_AUTH_ENABLED=true`. Configure the application's authentication secrets privately. Supply `UPSTOX_ANALYTICS_TOKEN` through the environment on the host and leave the trading access token unset. Never commit credentials or put them in URLs.
3. With dependencies installed, start the backend from `backend/` using `python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1`. Use authenticated requests. Read operations require `read:signals` and paper controls require `paper_trade`.
4. Check `GET /api/v1/bot/status` and stop any existing loop with `POST /api/v1/bot/stop`. Verify `live_trading_enabled` and `live_capital_ready` are both false in `GET /api/v1/bot/readiness`.

## Validate the feed during an open session

Check `GET /api/v1/bot/feed-status` across several polling cycles. The worker waits six seconds between REST polls. This is a sequence of snapshots and can miss intermediate price movements.

| Observation | Action |
| --- | --- |
| `fresh` | Require positive equal requested and valid counts, advancing poll time and an event age within the configured limit. Check a sample against independent exchange timestamps. |
| `partial` or `stale_or_unavailable` | Suspend new paper runs. Inspect missing instruments, market session, clock and provider status. |
| `waiting`, `missing_token`, `market_closed` or `simulation` | No authenticated fresh feed has been demonstrated for the current session. |

A healthy feed cannot establish a trading edge. New swing entries require a daily score dated the previous weekday in India. Until an exchange holiday calendar is integrated, the system conservatively skips entries after a weekday holiday. The order checks separately require a fresh price and a two-sided book. Stale or incomplete exit quotes can delay a simulated stop. Review open positions and the journal after any interruption.

## Evaluate one frozen strategy

1. Build a new schema 9 candidate from complete, licensed daily history with point-in-time membership. Older reports are incompatible. Reserve untouched future sessions before tuning. Previously examined holdouts count as research data.
2. On a clean instance, use `POST /api/v1/bot/train` with `{"include_swing":true,"include_stress":true,"run_paper_cycle":false,"async_mode":true}`. Poll the returned job URL. Verify history coverage and all stage outcomes. A completed job alone is insufficient.
3. Inspect `GET /api/v1/bot/readiness`. Record the run ID, model digest, data cutoff, configuration, costs, individual gates and matching stress results. A failed gate limits the candidate to research. Archive the model and reports before any manual retraining. Nightly drift checks do not initiate retraining.
4. For a supervised simulation use `POST /api/v1/bot/run-cycle` with `{"auto_strategy":"swing_cnc"}`. Inspect entries, exits and skip reasons. A cycle can legitimately produce zero orders. For a monitored paper loop, use `POST /api/v1/bot/start` with `{"market_mode":"stocks","auto_strategy":"swing_cnc"}`. Check `GET /api/v1/bot/journal`, positions and cash. Stop with `POST /api/v1/bot/stop` and verify `is_running=false`.
5. Keep manual simulations separate. Reconcile each fill and all costs. Track net profit, drawdown, trade count, profit factor, uncertainty and benchmark returns over the same period. Restart the evaluation window if the strategy changes. Verify missed polls, partial fills, restarts and daily loss handling in isolation.

Real-money readiness requires separate authenticated broker reconciliation, independent validation on unseen data, prospective results after costs, and operational review. This procedure does not enable it.

## Local PC workflow

On the V2 branch, with backend requirements installed in your Python environment, double-click `Prepare-Paper-Data.bat` on Windows. Alternatively, run `python backend/prepare_paper.py` from the project root. Existing daily history stays on disk. If the cache is missing, the tool requests daily data using your locally configured Upstox token. It never submits orders. Use `--refresh` to request a fresh download without replacing the app cache.

The only ZIP member is a reconstructed file of timestamps, open, high, low, close and volume for recognized symbols. The ZIP is saved to `backend/data/paper-candles.zip`. Nothing is uploaded. Only share market data if your terms allow it.

To keep prices private, run `python backend/prepare_paper.py --evaluate` with the project environment configured. This uses the existing cache or fetches missing history. Add `--refresh` to explicitly download. The command produces `backend/data/paper-diagnostics.json` containing performance metrics, stress results and failed checks. It does not replace the active model. Only use output from a successful run.

Version 9 reserves sessions from 24 December 2026 onward for evaluation. Each label needs another 15 trading sessions to mature. Until there are 40 labeled dates after the cutoff and sufficient earlier training history, any trailing test is for research only. Do not tune against the reserved sample. The policy uses the primary swing forecast with up to four new entries per five-session rebalance and ten concurrent positions. Paper execution still has additional real-time risk, quote and news checks. Simulation cannot validate the behavior of those checks under real market conditions.
