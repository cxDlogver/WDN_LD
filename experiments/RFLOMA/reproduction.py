"""Run the seven RFLOMA experiments directly from the measurement workbooks."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from wdn_ld.datasets.data_preprocessing.leakage_truth import merge_leakage_demands
from wdn_ld.datasets.data_preprocessing.measurements import read_dataset
from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pressure_correction_workflow import (
    NETWORK_SCENARIOS, YEARS, ZONE_SENSORS, run as rebuild_pressure_features,
)
from wdn_ld.paths import RUN_ID, RUN_ROOT, prepared_output, simulation_input

from .experiment import run_case
from .experiment_cases import CASES
from .experiment_report import write_tables


def _convert_workbook(name):
    read_dataset(simulation_input(name).parent, name, refresh=True)
    return name


def _score(name):
    return run_case(name, return_details=name in {"baseline", "no-fuzzy-inference"})[-1]


def _collect(function, names, workers):
    if workers == 1:
        return list(map(function, names))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, names))


def prepare_inputs(workers=1):
    """Import the fixed localization template and rebuild all measurement caches."""
    if workers < 1:
        raise ValueError("workers must be positive")
    source = Path(__file__).with_name("data") / "pipe_response_membership.csv"
    template = pd.read_csv(source, index_col=0, float_precision="round_trip")
    if template.shape != (33, 905) or template.isna().any().any():
        raise ValueError(f"Invalid pipe response template: {source}")
    template.to_pickle(prepared_output("pipe_response_membership.pickle"))
    merge_leakage_demands()
    names = [f"pump_calibration_{zone}" for zone in ZONE_SENSORS]
    names += [f"{stem}_{year}" for stems in NETWORK_SCENARIOS.values()
              for stem in stems for year in YEARS]
    _collect(_convert_workbook, names, workers)


def run_reproduction(*, mse_backend="paper", runtime_path=None, export_pressure_csv=False,
                     workers=1):
    """Rebuild measurements, train both zones and evaluate each case once."""
    print("1/3  Reading 10 workbooks and preparing evaluation inputs", flush=True)
    prepare_inputs(workers)
    print("2/3  Training 33 pump response models and correcting pressures", flush=True)
    pressure_outputs = rebuild_pressure_features(
        export_pressure_csv=export_pressure_csv,
        retrain_models=True,
        refresh_measurements=True,
        mse_backend=mse_backend,
        runtime_path=runtime_path,
    )
    print("3/3  Detecting, localizing and scoring seven cases", flush=True)
    scores = dict(zip(CASES, _collect(_score, CASES, workers)))
    summary_path = write_tables(scores)
    return {
        "scores": scores,
        "summary_path": summary_path,
        "pressure_outputs": pressure_outputs,
        "run_root": RUN_ROOT,
        "run_id": RUN_ID,
    }
