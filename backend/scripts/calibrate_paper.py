"""Offline paper threshold study. Run from backend with python -m scripts.calibrate_paper."""
import json
from pathlib import Path
import pandas as pd
from intelligence import swing_alpha as sa


def main():
    panel = sa.build_swing_panel(json.loads(Path(sa.DAILY_CACHE_PATH).read_text()))
    features = sa.SWING_FEATURE_COLUMNS
    panel = panel.dropna(subset=[*features, "fwd_15d", "label_end"])
    # Purge labels across folds. No historical news or options are imputed.
    folds = []
    for year in range(2023, 2027):
        train = panel[panel.label_end.dt.year < year]
        test = panel[panel.dt.dt.year == year].copy()
        model = sa._make_swing_pipeline(len(train) * .04, True, model_family="gpu_ensemble")
        model.set_params(regressor__xgb_gpu__tree_method="hist", regressor__xgb_gpu__predictor="cpu_predictor",
                         regressor__xgb_gpu__gpu_id=-1, regressor__lgbm__n_jobs=3)
        target = train["fwd_15d"].clip(-sa.SWING_TARGET_CLIP_PCT, sa.SWING_TARGET_CLIP_PCT)
        model.fit(train[features], target)
        test["gross"] = model.predict(test[features])
        test["year"] = year
        folds.append(test)
    frame = pd.concat(folds)
    # Approximate a single funded slot at two account sizes. This is a signal
    # study on the cached universe, not a portfolio or execution backtest.
    for slot in (6000, 10000):
        value = (slot // frame.close) * frame.close
        cost = value.map(lambda v: sa.compute_swing_trade_cost_inr(v)["total_cost_pct"] if v else float("inf"))
        net = frame.gross - cost
        score = .60 * (net / 4).clip(-1, 1)
        realized = frame.fwd_15d - cost
        rows = []
        for threshold in (.04, .06, .08, .10, .12, .15, .20, .30, .75):
            eligible = (net >= .25) & (score > threshold)
            dev = realized[eligible & (frame.year < 2026) & (frame.label_end.dt.year < 2026)]
            hold = realized[eligible & (frame.year == 2026)]
            rows.append((threshold, len(dev), dev.mean(), len(hold), hold.mean()))
        # Require 100 observations and shrink small samples toward zero.
        best = max((r for r in rows if r[1] >= 100), key=lambda r: r[2]*r[1]/(r[1]+100), default=None)
        print(slot, "selected", best)
        print(pd.DataFrame(rows, columns=["threshold","dev_n","dev_mean","hold_n","hold_mean"]))


if __name__ == "__main__":
    main()
