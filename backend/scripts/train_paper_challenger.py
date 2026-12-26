"""Run python -m scripts.train_paper_challenger from backend. No order or promotion access."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch

from intelligence import paper_models as pm
from intelligence import swing_alpha as sa


def refit_baseline(frame):
    pipeline = sa._make_swing_pipeline(len(frame)*.04, True, model_family="gpu_ensemble")
    pipeline.set_params(regressor__xgb_gpu__tree_method="hist", regressor__xgb_gpu__predictor="cpu_predictor",
                        regressor__xgb_gpu__gpu_id=-1, regressor__lgbm__n_jobs=3)
    target = frame["y15"].clip(-sa.SWING_TARGET_CLIP_PCT, sa.SWING_TARGET_CLIP_PCT)
    return pipeline.fit(frame[sa.SWING_FEATURE_COLUMNS], target)


def main():
    torch.set_num_threads(3)
    df = pm.panel(json.loads(sa.DAILY_CACHE_PATH.read_text(encoding="utf8")))
    cost = sa.compute_swing_trade_cost_inr(10000)["total_cost_pct"]
    folds, log = [], []
    for year in (2023, 2024, 2025, 2026):
        train = df[df.end15.dt.year < year]
        test = df[(df.dt.dt.year == year) & (df.end15.dt.year == year)].copy()
        assert train.end15.max() < test.dt.min()
        log.append(dict(year=year, train_label_end=str(train.end15.max().date()), test_start=str(test.dt.min().date()),
                        test_end=str(test.dt.max().date()), train=len(train), test=len(test)))
        print(log[-1], flush=True)
        models = pm.train(train)
        for h, pred in pm.predict(models, test).items():
            for name, col in zip(pm.MODELS, pred.T):
                test[f"{name}{h}"] = col
        if year < 2026:
            folds.append(test)
    # Last year stays entirely outside both fitting and calibration.
    params = pm.train_regimes(pd.concat(folds), cost)
    baseline = refit_baseline(train)
    test["champion"] = baseline.predict(test[sa.SWING_FEATURE_COLUMNS])
    metrics = {}
    for h in pm.DAYS:
        for regime in pm.REGIMES:
            mask = test.regime == regime
            if not mask.any():
                continue
            par = params[regime, h]
            scores = pm.blend(test.loc[mask, [f"{n}{h}" for n in pm.MODELS]].to_numpy(), par)
            test.loc[mask, "challenger"] = scores
            test.loc[mask, "prob"] = par["calibrator"].predict_proba(scores[:, None])[:, 1]
        actual = test[f"y{h}"]
        metrics[h] = dict(mae_pp=float((actual-test.challenger).abs().mean()),
                          brier=float(((test.prob-(actual>cost).astype(float))**2).mean()),
                          direction_accuracy=float(((actual>0)==(test.challenger>0)).mean()))
    # Identical non-overlapping top-five selection for both signal series.
    samples = test[test.dt.isin(test.dt.drop_duplicates().iloc[::15])]
    stats = {}
    for key in ("champion", "challenger"):
        top = samples.sort_values(key, ascending=False).groupby("dt").head(5)
        stats[key] = pm.performance(top.groupby("dt").y15.mean() - cost)
    report = dict(folds=log, metrics=metrics, comparison=stats, reference_inr=10000, cost_pct=cost,
                  historical_pass=pm.better(stats["champion"], stats["challenger"]),
                  baseline="Refitted swing ensemble, equal top five every 15 sessions, fixed reference costs")
    print(json.dumps(report), flush=True)
    version = "paper-v1-" + str(df.dt.max().date()) + "-" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%d%H%M%S")
    tmp = pm.MODEL.with_suffix(".joblib.partial")
    joblib.dump(dict(version=version, models=models, params=params, report=report), tmp)
    os.replace(tmp, pm.MODEL)


if __name__ == "__main__":
    main()

