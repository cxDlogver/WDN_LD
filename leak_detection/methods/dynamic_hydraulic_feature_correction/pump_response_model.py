"""Learn and subtract pump-flow effects on the pressure deficit."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from wdn_ld.datasets.data_preprocessing.measurements import time_indexed

from .compatible_mse import compatible_mse_training


def _difference_inputs(reference_dataset, observed_dataset):
    """Align the 15-minute reference with an observed scenario and subtract.

    Returns reference/observed pump flows, their difference, and the raw
    pressure difference on the common time axis.
    """
    def difference(sheet):
        reference = time_indexed(reference_dataset[sheet]).iloc[::3]
        return reference - time_indexed(observed_dataset[sheet])

    flow_frame = difference("Flows (m3_h)").dropna()
    pump_flow_diff = flow_frame["PUMP_1"]
    reference_flow = time_indexed(reference_dataset["Flows (m3_h)"]).iloc[::3]["PUMP_1"]
    observed_flow = time_indexed(observed_dataset["Flows (m3_h)"])["PUMP_1"]
    pressure_diff = difference("Pressures (m)").dropna()
    return {
        "reference_pump_flow": reference_flow.reindex(pump_flow_diff.index),
        "calibration_pump_flow": observed_flow.reindex(pump_flow_diff.index),
        "pump_flow_diff": pump_flow_diff,
        "pressure_diff": pressure_diff,
    }


def _pump_differences(no_leak, leak):
    """Sample the reference every 15 minutes and align the two scenarios by time."""
    inputs = _difference_inputs(no_leak, leak)
    return inputs["pump_flow_diff"], inputs["pressure_diff"]


def _build_features(pressure, pump_flow, y=None, w=0, q=48, warmup=0):
    """Build lagged pump-flow and optional pressure-history features.

    warmup is the total number of leading raw samples discarded from the
    feature matrix. Zero keeps the implicit q-1 lag warm-up; a value larger
    than q-1 (legacy main2 w=96 for the C-zone pump model) discards the extra
    leading rows as well.
    """
    target = y if y is not None else pressure
    df = pd.DataFrame({"Y": target})
    for i in range(q):
        df[f"pump_flow_{i}"] = pump_flow.shift(i)
    for j in range(w):
        df[f"pressure_{j}"] = pressure.shift(j)
    feature_cols = [f"pump_flow_{i}" for i in range(q)] + [f"pressure_{j}" for j in range(w)]
    valid = df[feature_cols + ["Y"]].dropna().index
    extra_skip = max(0, int(warmup) - (q - 1))
    if extra_skip:
        if extra_skip >= len(valid):
            raise ValueError("warmup leaves no feature rows")
        valid = valid[extra_skip:]
    return df.loc[valid, feature_cols].to_numpy(), df.loc[valid, "Y"].to_numpy(), valid


def _split_dataset(X, Y, size):
    if size < 1:
        return train_test_split(X, Y, train_size=size, shuffle=False)
    return X, None, Y, None


def _validate_mse_backend(mse_backend):
    if mse_backend not in {"paper", "sklearn"}:
        raise ValueError(f"Unknown MSE backend: {mse_backend}")
    return mse_backend


def _train_pump_model(pressure, pump_flow, y=None, w=0, q=48, size=0.9,
                      n_estimators=200, random_state=42, warmup=0,
                      mse_backend="paper", runtime_path=None):
    """Train one random-forest model for a single sensor."""
    _validate_mse_backend(mse_backend)
    X, Y, _ = _build_features(pressure, pump_flow, y=y, w=w, q=q, warmup=warmup)
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Pump-response training features and targets must be finite")
    X_train, X_test, Y_train, Y_test = _split_dataset(X, Y, size)
    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1
    )
    if mse_backend == "paper":
        with compatible_mse_training(runtime_path):
            model.fit(X_train, Y_train)
    else:
        model.fit(X_train, Y_train)
    return model


def predict_pump_response(model, pressure, pump_flow, y=None, w=0, q=48, warmup=0):
    """Predict the pump-induced pressure response on its original time index."""
    X, _, index = _build_features(pressure, pump_flow, y=y, w=w, q=q, warmup=warmup)
    prediction = model.predict(X)
    return pd.Series(prediction, index=pd.DatetimeIndex(index))


def evaluate_pump_response(models, pressure_diff, pump_flow_diff, sensors, *,
                           w=0, q=48, size=0.9, warmup=0, prediction_warmup=0):
    """Score existing models on a chronological train/test split."""
    predicted = pd.DataFrame(index=pressure_diff.index, columns=list(sensors), dtype=float)
    metrics = {}
    train_index = pd.DatetimeIndex([])
    test_index = pd.DatetimeIndex([])
    for sensor in sensors:
        X, Y, index = _build_features(pressure_diff[sensor], pump_flow_diff, w=w, q=q, warmup=warmup)
        X_train, X_test, Y_train, Y_test = _split_dataset(X, Y, size)
        train_index = pd.DatetimeIndex(index[:len(X_train)])
        if X_test is not None:
            test_index = pd.DatetimeIndex(index[len(X_train):])
            Y_pred = models[sensor].predict(X_test)
            mse = mean_squared_error(Y_test, Y_pred)
            metrics[sensor] = {
                "MSE": float(mse),
                "RMSE": float(np.sqrt(mse)),
                "MAE": float(mean_absolute_error(Y_test, Y_pred)),
                "R²": float(r2_score(Y_test, Y_pred)),
            }
        else:
            test_index = pd.DatetimeIndex([])
        predicted[sensor] = predict_pump_response(
            models[sensor], pressure_diff[sensor], pump_flow_diff, w=w, q=q,
            warmup=prediction_warmup,
        ).reindex(predicted.index)
    return {
        "predicted_pressure_diff": predicted,
        "train_index": train_index,
        "test_index": test_index,
        "metrics": metrics,
    }


def train_pump_models(reference_dataset, calibration_dataset, sensors, *,
                      w=0, q=48, size=0.9, n_estimators=200, random_state=42,
                      warmup=0, prediction_warmup=0, mse_backend="paper",
                      runtime_path=None):
    """Train per-sensor pump response models from calibration measurements."""
    _validate_mse_backend(mse_backend)
    inputs = _difference_inputs(reference_dataset, calibration_dataset)
    pump_flow_diff = inputs["pump_flow_diff"]
    pressure_diff = inputs["pressure_diff"]
    models = {}
    for sensor in sensors:
        models[sensor] = _train_pump_model(
            pressure_diff[sensor], pump_flow_diff,
            w=w, q=q, size=size, n_estimators=n_estimators, random_state=random_state,
            warmup=warmup, mse_backend=mse_backend, runtime_path=runtime_path,
        )
    summary = evaluate_pump_response(
        models, pressure_diff, pump_flow_diff, sensors, w=w, q=q, size=size,
        warmup=warmup, prediction_warmup=prediction_warmup,
    )
    details = {**inputs, **summary, "models": models}
    return models, details
