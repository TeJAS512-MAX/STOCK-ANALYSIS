"""Offline training and fixed-weight ablation against the frozen paper challenger."""
import json
import os

import joblib
import numpy as np
import torch

from intelligence import paper_models as pm
from intelligence import sequence_research as seq


def main():
    torch.set_num_threads(2)
    torch.manual_seed(607)
    data = json.loads((pm.ROOT / "historical_candles_upstox_daily.json").read_text(encoding="utf8"))
    frame = pm.panel(data)
    del data
    train = frame[frame.end15.dt.year < 2026]
    test = frame[(frame.dt.dt.year == 2026) & (frame.end15.dt.year == 2026)]
    assert train.end15.max() < test.dt.min()
    # Thin dates, not symbols, to reduce overlapping labels and CPU usage.
    train = train[train.dt.isin(train.dt.drop_duplicates().iloc[::4])]
    cols = [f"y{h}" for h in pm.DAYS]
    x = seq.inputs(train)
    y = torch.from_numpy(train[cols].to_numpy(np.float32).clip(-18, 18))
    actual = test[cols].to_numpy()
    print("Training / test", len(x), len(test), flush=True)
    states = {}
    for name, cls in zip(seq.NAMES, (seq.Recurrent, seq.Attention)):
        model = cls()
        seq.train(model, x, y)
        states[name] = model.state_dict()
    result = {"states": states, "train_size": len(x), "test_size": len(test),
              "last_training_label": str(train.end15.max().date()), "test_start": str(test.dt.min().date()),
              "test_end": str(test.dt.max().date()), "trained_through": str(test.end15.max().date())}
    preds = seq.forecasts(test, result)
    bundle = joblib.load(pm.MODEL)
    result["baseline_version"] = bundle["version"]
    base = np.zeros_like(actual)
    for i, (h, pred) in enumerate(pm.predict(bundle["models"], test).items()):
        for regime in pm.REGIMES:
            ids = (test.regime == regime).to_numpy()
            base[ids, i] = pm.blend(pred[ids], bundle["params"][regime, h])
    preds["baseline"] = base
    preds["combined"] = .8*base + .1*preds["lstm"] + .1*preds["transformer"]
    result["metrics"] = {}
    for name, prediction in preds.items():
        assert np.isfinite(prediction).all()
        sample = test[["dt", "y15"]].assign(score=prediction[:, -1])
        sample = sample[sample.dt.isin(sample.dt.drop_duplicates().iloc[::15])]
        picks = sample.sort_values("score", ascending=False).groupby("dt").head(5)
        stats = pm.performance(picks.groupby("dt").y15.mean() - bundle["report"]["cost_pct"])
        result["metrics"][name] = {
            "mae": np.abs(prediction-actual).mean(0).round(4).tolist(),
            "accuracy": ((prediction > 0) == (actual > 0)).mean(0).round(5).tolist(),
            "basket": stats}
    print(json.dumps(result["metrics"]), flush=True)
    tmp = seq.ARTIFACT.with_suffix(".partial")
    torch.save(result, tmp)
    os.replace(tmp, seq.ARTIFACT)


if __name__ == "__main__":
    main()

