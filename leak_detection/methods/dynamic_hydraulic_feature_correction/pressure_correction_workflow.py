"""Generate pump-corrected pressure features from simulated hydraulic measurements."""

import pickle

import pandas as pd

from wdn_ld.datasets.data_preprocessing.measurements import read_dataset
from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.paths import (
    prepared_input, prepared_output, pressure_filename, save_pickle, simulation_input,
)

from .pump_response_model import (
    _difference_inputs, evaluate_pump_response, predict_pump_response, train_pump_models,
)

ZONE_SENSORS = {"AB": DMA_AB_sensors, "C": DMA_C_sensors}
# Historical pump-response model recipes that produced the paper results:
# AB uses test4.ipynb train_rf_model(k=0, q=48, size=0.7, n_estimators=200,
# random_state=42); C uses main2.ipynb train_model(w=96, q=48, size=1.0,
# n_estimators=200, random_state=42), where w=96 adds a 96-sample warm-up.
PUMP_RESPONSE_TRAINING_CONFIGS = {
    "AB": {
        "size": 0.7,
        "warmup": 0,
        "prediction_warmup": 0,
        "mse_backend": "paper",
    },
    "C": {
        "size": 1.0,
        "warmup": 96,
        "prediction_warmup": 0,
        "mse_backend": "paper",
    },
}
_PREDICTION_WARMUP_BY_SENSOR = {
    sensor: config["prediction_warmup"]
    for zone, config in PUMP_RESPONSE_TRAINING_CONFIGS.items()
    for sensor in ZONE_SENSORS[zone]
}
NETWORK_SCENARIOS = {
    "ideal": ("leak_dataset", "no_leak_dataset"),
    "real": ("real_dataset", "real_no_dataset"),
}
YEARS = (2018, 2019)
NETWORKS = ("ideal", "real")
STATUSES = ("raw", "corrected")


def _read_measurements(name, *, refresh=False):
    """Read a scenario cache; refresh reads the active workbook cache or workbook."""
    if refresh:
        cache = prepared_output(
            f"{name}.pickle", preprocessing_group="annual_simulation_cache"
        )
        if cache.is_file():
            with cache.open("rb") as stream:
                return pickle.load(stream)
        return read_dataset(simulation_input(name).parent, name, refresh=True)
    return read_dataset(simulation_input(name).parent, name)


def _model_name(zone):
    return f"pump_response_model_{zone}.pickle"


def _calibration_name(zone):
    return f"pump_calibration_{zone}"


def _predict_correction(models, raw_pressure_diff, pump_flow_diff):
    """Predict pump responses for all available sensors and subtract them."""
    predicted = pd.DataFrame(index=raw_pressure_diff.index, columns=raw_pressure_diff.columns, dtype=float)
    for sensor in raw_pressure_diff.columns:
        if sensor not in models:
            continue
        response = predict_pump_response(
            models[sensor], raw_pressure_diff[sensor], pump_flow_diff, q=48,
            warmup=_PREDICTION_WARMUP_BY_SENSOR.get(sensor, 0),
        )
        predicted[sensor] = response.reindex(predicted.index)
    filled = predicted.fillna(0)
    corrected = raw_pressure_diff - filled
    return corrected, predicted, filled


def prepare_pump_models(zone="AB", *, return_details=False, retrain=False,
                        refresh_measurements=False, mse_backend="paper",
                        runtime_path=None):
    """Load a zone pump model or train it from its cross-zone calibration scenario."""
    if zone not in ZONE_SENSORS:
        raise ValueError(f"Unknown pump model zone: {zone}")
    sensors = ZONE_SENSORS[zone]
    model_path = prepared_input(_model_name(zone))

    if model_path.exists() and not return_details and not retrain:
        with model_path.open("rb") as stream:
            return pickle.load(stream)

    reference = _read_measurements(
        "no_leak_dataset_2018", refresh=refresh_measurements
    )
    calibration = _read_measurements(
        _calibration_name(zone), refresh=refresh_measurements
    )

    config = PUMP_RESPONSE_TRAINING_CONFIGS[zone]
    backend = mse_backend if mse_backend is not None else config["mse_backend"]
    if model_path.exists() and not retrain:
        with model_path.open("rb") as stream:
            models = pickle.load(stream)
    else:
        models, _ = train_pump_models(
            reference, calibration, sensors,
            size=config["size"], warmup=config["warmup"],
            prediction_warmup=config["prediction_warmup"],
            mse_backend=backend, runtime_path=runtime_path,
        )
        save_pickle(prepared_output(_model_name(zone)), models)

    if not return_details:
        return models
    inputs = _difference_inputs(reference, calibration)
    summary = evaluate_pump_response(
        models, inputs["pressure_diff"], inputs["pump_flow_diff"], sensors,
        size=config["size"], warmup=config["warmup"],
        prediction_warmup=config["prediction_warmup"],
    )
    return {**inputs, **summary, "models": models}


def predict_pressure_measurements(observed_dataset, reference_name="no_leak_dataset_2018"):
    """Correct an arbitrary measurement dict with both zone models.

    Returns (corrected, predicted_response, raw_pressure_diff, pump_flow_diff),
    matching the fields used by multi-leak experiments.
    """
    models = {}
    for zone in ZONE_SENSORS:
        models.update(prepare_pump_models(zone=zone))
    reference = _read_measurements(reference_name)
    inputs = _difference_inputs(reference, observed_dataset)
    corrected, _, filled = _predict_correction(
        models, inputs["pressure_diff"], inputs["pump_flow_diff"]
    )
    return corrected, filled, inputs["pressure_diff"], inputs["pump_flow_diff"]


def _write_pressure(filename, data):
    target = prepared_output(filename)
    save_pickle(target, data)
    return target


def generate_pressure_features(network="ideal", year=2018, *, return_details=False,
                               refresh_measurements=False):
    """Generate raw and pump-corrected annual pressure differences."""
    if network not in NETWORK_SCENARIOS:
        raise ValueError(f"Unknown network: {network}")
    if year not in YEARS:
        raise ValueError(f"Unsupported year: {year}")
    leak_stem, control_stem = NETWORK_SCENARIOS[network]
    reference = _read_measurements(
        f"{control_stem}_{year}", refresh=refresh_measurements
    )
    observed = _read_measurements(
        f"{leak_stem}_{year}", refresh=refresh_measurements
    )
    inputs = _difference_inputs(reference, observed)
    pump_flow_diff = inputs["pump_flow_diff"]
    raw_pressure_diff = inputs["pressure_diff"]

    models = {}
    for zone in ZONE_SENSORS:
        models.update(prepare_pump_models(zone=zone))
    corrected, predicted, _ = _predict_correction(models, raw_pressure_diff, pump_flow_diff)

    _write_pressure(pressure_filename(network, year, "raw"), raw_pressure_diff)
    _write_pressure(pressure_filename(network, year, "corrected"), corrected)

    if not return_details:
        return corrected
    return {
        "reference_pump_flow": inputs["reference_pump_flow"],
        "observed_pump_flow": inputs["calibration_pump_flow"],
        "pump_flow_diff": pump_flow_diff,
        "raw_pressure_diff": raw_pressure_diff,
        "predicted_pump_response": predicted,
        "corrected_pressure_diff": corrected,
    }


def prepare_pressure_features(network="ideal", period="2018_2019", *, rebuild=False):
    """Reuse or generate DHFC features and return the corrected pressure table."""
    if network not in NETWORK_SCENARIOS:
        raise ValueError(f"Unknown network: {network}")
    period = str(period)
    if period not in ("2018", "2019", "2018_2019"):
        raise ValueError(f"Unsupported period: {period}")
    years = YEARS if period == "2018_2019" else (int(period),)
    rebuilt = False
    for year in years:
        raw_path = prepared_input(pressure_filename(network, year, "raw"))
        corrected_path = prepared_input(pressure_filename(network, year, "corrected"))
        if rebuild or not raw_path.is_file() or not corrected_path.is_file():
            generate_pressure_features(network=network, year=year)
            rebuilt = True
    if period == "2018_2019":
        combined_raw_name = pressure_filename(network, None, "raw")
        combined_corrected_name = pressure_filename(network, None, "corrected")
        combined_raw = prepared_input(combined_raw_name)
        combined_corrected = prepared_input(combined_corrected_name)
        if rebuild or rebuilt or not combined_raw.is_file() or not combined_corrected.is_file():
            combine_pressure_features()
            combined_raw = prepared_input(combined_raw_name)
            combined_corrected = prepared_input(combined_corrected_name)
        target = combined_corrected
    else:
        target = prepared_input(pressure_filename(network, period, "corrected"))
    return pd.read_pickle(target)


def combine_pressure_features(*, export_pressure_csv=False):
    """Concatenate annual pressure tables into the 2018_2019 tables."""
    outputs = []
    for network in NETWORKS:
        for status in STATUSES:
            annual = [
                pd.read_pickle(prepared_input(pressure_filename(network, year, status)))
                for year in YEARS
            ]
            combined = pd.concat(annual)
            target = _write_pressure(pressure_filename(network, None, status), combined)
            if export_pressure_csv:
                combined.to_csv(target.with_suffix(".csv"))
            outputs.append(target)
    return outputs


def run(*, export_pressure_csv=False, retrain_models=False,
        refresh_measurements=False, mse_backend="paper", runtime_path=None):
    """Prepare models, rebuild all annual features and combine the two years."""
    for zone in ZONE_SENSORS:
        prepare_pump_models(
            zone=zone,
            retrain=retrain_models,
            refresh_measurements=refresh_measurements,
            mse_backend=mse_backend,
            runtime_path=runtime_path,
        )
    for network in NETWORKS:
        for year in YEARS:
            generate_pressure_features(
                network=network, year=year,
                refresh_measurements=refresh_measurements,
            )
    return combine_pressure_features(export_pressure_csv=export_pressure_csv)
