"""Causal daily panel and independent paper research models. No broker access."""
from pathlib import Path

import numpy as np
import pandas as pd

from intelligence.paper_features_v1 import SWING_FEATURE_COLUMNS, build_swing_feature_panel

ROOT = Path(__file__).resolve().parents[1] / "data"
MODEL = ROOT / "paper_multihorizon.joblib"
DAYS = (1, 5, 10, 15)
MODELS = ("lightgbm", "catboost", "temporal_cnn")
REGIMES = ("bull", "bear", "sideways")
FEATURES = SWING_FEATURE_COLUMNS + ["sector_rel_mom_20", "mkt_ret_20", "mkt_vol_20", "mkt_above_sma200"]
SEQUENCE = ["ret_1", "vol_ratio", "gap_pct", "mkt_ret_1"]
WINDOW = 12
LAGS = [f"{c}_{lag}" for lag in reversed(range(WINDOW)) for c in SEQUENCE]


def panel(data):
    df = build_swing_feature_panel(data, include_targets=False)
    groups = df.groupby("symbol", sort=False)
    shifted = [groups[SEQUENCE].shift(i) for i in reversed(range(WINDOW))]
    lagged = pd.concat(shifted, axis=1)
    lagged.columns = LAGS
    df["regime"] = np.select(
        [(df.mkt_ret_20 > 1) & (df.mkt_above_sma200 == 1),
         (df.mkt_ret_20 < -1) & (df.mkt_above_sma200 == 0)],
        ["bull", "bear"], default="sideways")
    entry = groups.open.shift(-1)
    for h in DAYS:
        df[f"y{h}"] = (groups.close.shift(-h) / entry - 1) * 100
        df[f"end{h}"] = groups.dt.shift(-h)
    return pd.concat([df, lagged], axis=1).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + LAGS)


def sequence(df):
    raw = df[LAGS].to_numpy(np.float32).reshape(-1, WINDOW, len(SEQUENCE))
    return np.clip(raw / np.array([2, 2, 2, 1], np.float32), -5, 5).transpose(0, 2, 1).copy()


def network():
    from torch import nn
    return nn.Sequential(nn.Conv1d(len(SEQUENCE), 12, 3), nn.ReLU(),
                         nn.Conv1d(12, 8, 3), nn.ReLU(), nn.Flatten(),
                         nn.Linear(8 * (WINDOW - 4), 16), nn.ReLU(), nn.Linear(16, len(DAYS)))


def train(df):
    import torch
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    torch.manual_seed(431)
    x = df[FEATURES].astype("float32")
    y = df[[f"y{h}" for h in DAYS]].to_numpy(np.float32).clip(-18, 18)
    trees = []
    for col in y.T:
        light = LGBMRegressor(n_estimators=65, num_leaves=9, learning_rate=.045,
                              min_child_samples=180, reg_lambda=10, random_state=431,
                              n_jobs=3, verbosity=-1)
        cat = CatBoostRegressor(iterations=65, depth=4, learning_rate=.055, l2_leaf_reg=12,
                                thread_count=3, allow_writing_files=False, random_seed=431, verbose=False)
        trees.append((light.fit(x, col), cat.fit(x, col)))
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    inputs, targets = torch.from_numpy(sequence(df)), torch.from_numpy(y)
    for _ in range(5):
        for ids in torch.randperm(len(y)).split(1024):
            opt.zero_grad()
            loss = torch.nn.functional.smooth_l1_loss(model(inputs[ids]), targets[ids], beta=2.)
            loss.backward()
            opt.step()
    return trees, model.state_dict()


def predict(models, df):
    import torch
    trees, state = models
    net = network()
    net.load_state_dict(state)
    net.eval()
    with torch.inference_mode():
        neural = net(torch.from_numpy(sequence(df))).numpy()
    x = df[FEATURES].astype("float32")
    return {h: np.column_stack((light.predict(x, num_threads=2), cat.predict(x, thread_count=2), neural[:, i]))
            for i, (h, (light, cat)) in enumerate(zip(DAYS, trees))}


def weights(actual, predictions):
    """Limit concentration and adapt to each specialist's held-out squared errors."""
    errors = np.square(predictions - np.asarray(actual)[:, None]).mean(axis=0)
    relative = errors / max(errors.mean(), 1e-8)
    raw = np.exp(-np.clip((relative - 1) * 25, -3, 3))
    return .15 / len(raw) + .85 * raw / raw.sum()


def blend(predictions, params):
    return predictions @ params["weights"] + params["offset"]


def train_regimes(oof, cost):
    from sklearn.linear_model import LogisticRegression
    params = {}
    for regime in REGIMES:
        subset = oof[oof.regime == regime]
        if len(subset) < 300:
            raise ValueError(f"Insufficient calibration rows for {regime}")
        for h in DAYS:
            actual = subset[f"y{h}"].to_numpy()
            preds = subset[[f"{name}{h}" for name in MODELS]].to_numpy()
            w = weights(actual, preds)
            # Separate shrunk residual models for each horizon and regime.
            offset = float(np.clip(np.mean(actual - preds @ w) * .25, -.5, .5))
            p = dict(weights=w, offset=offset, count=len(actual))
            score = blend(preds, p)
            p["calibrator"] = LogisticRegression(C=.5).fit(score.reshape(-1, 1), actual > cost)
            params[regime, h] = p
    return params


def performance(values):
    v = np.array(values, dtype=float)
    return {"count": len(v), "mean_net_pct": round(float(v.mean()), 4) if len(v) else None,
            "mean_over_std": round(float(v.mean() / v.std()), 5) if len(v) > 1 and v.std() > 0 else None}


def better(champion, challenger):
    return (all(p["mean_over_std"] is not None for p in [champion, challenger])
            and challenger["mean_net_pct"] > max(0., champion["mean_net_pct"])
            and challenger["mean_over_std"] > champion["mean_over_std"])

