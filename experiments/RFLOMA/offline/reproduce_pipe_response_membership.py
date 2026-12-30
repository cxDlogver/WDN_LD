"""Build a candidate pipe-response membership template from single-leak measurements."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction.pump_response_model import (
    predict_pump_response,
)
from wdn_ld.leak_localization.methods.pipe_response_membership import (
    build_pipe_response_membership,
)
from wdn_ld.paths import (
    CONFIG_ROOT,
    RUN_ROOT,
    network_path,
    prepared_input,
    save_pickle,
    simulation_input,
)


SENSORS = [
    "n54", "n105", "n114", "n163", "n188", "n288", "n296", "n332", "n342", "n410",
    "n415", "n429", "n458", "n469", "n495", "n506", "n516", "n519", "n549", "n613",
    "n636", "n644", "n679", "n722", "n726", "n740", "n752", "n769", "n215", "n229",
    "n1", "n4", "n31",
]
STEP = pd.Timedelta("5min")
PREHEAT = 47


def _time_indexed(frame):
    frame = frame.copy()
    if "Timestamp" in frame.columns:
        frame = frame.set_index("Timestamp")
    frame.index = pd.to_datetime(frame.index)
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Measurement time index must be unique and increasing")
    return frame


def _load_models():
    models = {}
    paths = {}
    for zone in ("AB", "C"):
        path = prepared_input(f"pump_response_model_{zone}.pickle")
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pump response model: {path}")
        payload = pd.read_pickle(path)
        if not isinstance(payload, dict):
            raise TypeError(f"Pump response model must be a dict: {path}")
        for sensor, model in payload.items():
            if sensor in models:
                raise ValueError(f"Duplicate pump response model for sensor: {sensor}")
            models[sensor] = model
            paths[sensor] = str(path)
    missing = set(SENSORS) - set(models)
    if missing:
        raise ValueError(f"Missing pump response models for sensors: {sorted(missing)}")
    return models, paths


def _scenario_corrected_pressures(scenario_dir, base_pressures, base_flows, models):
    measurement_file = Path(scenario_dir) / "Measurements.pickle"
    if not measurement_file.is_file():
        raise FileNotFoundError(f"Missing single-leak sample: {measurement_file}")
    dataset = pd.read_pickle(measurement_file)
    for key in ("Pressures (m)", "Flows (m3_h)"):
        if key not in dataset:
            raise ValueError(f"Missing {key} in {measurement_file}")
    pressures = _time_indexed(dataset["Pressures (m)"])
    flows = _time_indexed(dataset["Flows (m3_h)"])
    if pressures.empty or not pressures.index.equals(flows.index):
        raise ValueError(f"Pressure and flow timestamps differ: {measurement_file}")
    if len(pressures.index) > 1:
        gaps = pressures.index[1:] - pressures.index[:-1]
        if not (gaps == STEP).all():
            raise ValueError(f"Expected a continuous 5-minute grid: {measurement_file}")
    reference_pressures = base_pressures.reindex(pressures.index)
    reference_flows = base_flows.reindex(flows.index)
    if reference_pressures.isna().any().any() or reference_flows.isna().any().any():
        raise ValueError(f"No-leak baseline does not cover scenario timestamps: {measurement_file}")
    raw_pressure_diff = reference_pressures[SENSORS] - pressures[SENSORS]
    flow_diff = reference_flows["PUMP_1"] - flows["PUMP_1"]

    corrected = pd.DataFrame(index=raw_pressure_diff.index, columns=SENSORS, dtype=float)
    for sensor in SENSORS:
        prediction = predict_pump_response(
            models[sensor], raw_pressure_diff[sensor], flow_diff, w=0, q=48
        )
        corrected[sensor] = raw_pressure_diff[sensor] - prediction.reindex(
            raw_pressure_diff.index
        ).fillna(0.0)
    return corrected


def _compare_templates(candidate, reference, path):
    if not isinstance(reference, pd.DataFrame):
        raise TypeError("Reference template must be a pandas DataFrame")
    if set(reference.index) != set(candidate.index) or set(reference.columns) != set(candidate.columns):
        raise ValueError("Reference template axes do not match candidate template")
    same_sensor_order = list(reference.index) == list(candidate.index)
    same_pipe_order = list(reference.columns) == list(candidate.columns)
    aligned = reference.loc[candidate.index, candidate.columns].astype(float)
    rows = []
    for pipe in candidate.columns:
        left = candidate[pipe].to_numpy(dtype=float)
        right = aligned[pipe].to_numpy(dtype=float)
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        cosine = float(np.dot(left, right) / denominator) if denominator else float("nan")
        left_top = list(candidate[pipe].nlargest(10).index)
        right_top = list(aligned[pipe].nlargest(10).index)
        rows.append({
            "pipe": pipe,
            "max_abs_diff": float(np.max(np.abs(left - right))),
            "cosine_similarity": cosine,
            "strongest_sensor_changed": candidate[pipe].idxmax() != aligned[pipe].idxmax(),
            "top10_sensors_changed": set(left_top) != set(right_top),
        })
    result = pd.DataFrame(rows, columns=[
        "pipe", "max_abs_diff", "cosine_similarity",
        "strongest_sensor_changed", "top10_sensors_changed",
    ])
    result.to_csv(path, index=False)
    return {
        "same_sensor_order": same_sensor_order,
        "same_pipe_order": same_pipe_order,
        "max_abs_diff": float(result["max_abs_diff"].max()) if len(result) else 0.0,
        "rows": len(result),
    }


def build(run_id, compare=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(run_id)):
        raise ValueError("run-id must be a single directory name")

    output_dir = Path(RUN_ROOT) / "experiments" / "RFLOMA" / "reproduction" / str(run_id)
    artifact = output_dir / "pipe_response_membership.pickle"
    if artifact.exists():
        raise FileExistsError(f"Output already exists, choose another run-id: {artifact}")

    cases = pd.read_csv(CONFIG_ROOT / "single_leak_cases.csv")
    if list(cases.columns) != ["pipe", "type"]:
        raise ValueError("single_leak_cases.csv must contain pipe and type columns")
    expected = list(cases[["pipe", "type"]].itertuples(index=False, name=None))
    if len(expected) != len(set(expected)):
        raise ValueError("Duplicate single-leak scenarios")
    if not expected:
        raise ValueError("Empty single-leak scenario list")

    root = simulation_input("single_leak")
    paths_by_case = {
        (pipe, kind): Path(root) / f"{pipe}_{kind}" / "Measurements.pickle"
        for pipe, kind in expected
    }
    missing = [path for path in paths_by_case.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing samples, first: {missing[0]}")

    network = wntr.network.WaterNetworkModel(str(network_path("L-TOWN_v2_Model.inp")))
    pipes = list(network.pipe_name_list)
    if len(pipes) != len(set(pipes)):
        raise ValueError("Duplicate pipe IDs in network model")

    no_leak = pd.read_pickle(prepared_input("no_leak_dataset_2018.pickle"))
    for key in ("Pressures (m)", "Flows (m3_h)"):
        if key not in no_leak:
            raise ValueError(f"Missing {key} in no-leak baseline")
    base_pressures = _time_indexed(no_leak["Pressures (m)"])
    base_flows = _time_indexed(no_leak["Flows (m3_h)"])
    models, model_paths = _load_models()

    if not set(SENSORS).issubset(base_pressures.columns):
        raise ValueError("No-leak baseline does not contain all sensors")
    if "PUMP_1" not in base_flows.columns:
        raise ValueError("No-leak baseline has no PUMP_1 flow column")

    responses = (
        (
            pipe,
            kind,
            _scenario_corrected_pressures(
                paths_by_case[(pipe, kind)].parent, base_pressures, base_flows, models
            ),
        )
        for pipe, kind in expected
    )
    template = build_pipe_response_membership(
        responses, SENSORS, pipes, expected, alpha=1.0, floor=1e-6
    )

    if artifact.exists():
        raise FileExistsError(f"Output already exists, choose another run-id: {artifact}")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_pickle(artifact, template)
    manifest = {
        "root": str(root),
        "sample_count": len(expected),
        "sensors": SENSORS,
        "pipes": pipes,
        "cases": [
            {"pipe": pipe, "type": kind, "file": str(paths_by_case[(pipe, kind)])}
            for pipe, kind in expected
        ],
        "model_paths": sorted(set(model_paths.values())),
    }
    (output_dir / "input_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    parameters = {
        "step": "5min",
        "q": 48,
        "w": 0,
        "preheat": PREHEAT,
        "alpha": 1.0,
        "floor": 1e-6,
        "mean_aggregation": "within_scenario_mean_then_sum_by_pipe",
    }
    (output_dir / "parameters.json").write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison = None
    if compare is not None:
        reference = pd.read_pickle(compare)
        comparison = _compare_templates(template, reference, output_dir / "comparison.csv")
    return {
        "artifact": artifact,
        "output_dir": output_dir,
        "shape": template.shape,
        "comparison": comparison,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="Build a candidate response template.")
    build_parser.add_argument("--run-id", required=True)
    build_parser.add_argument("--compare", default=None)
    args = parser.parse_args(argv)
    if args.command == "build":
        result = build(args.run_id, compare=args.compare)
        print(f"Wrote {result['artifact']} shape={result['shape']}")


if __name__ == "__main__":
    main()
