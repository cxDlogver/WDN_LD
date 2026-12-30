"""Coordinate the RFLOMA identification, localization and evaluation stages."""

import argparse
import pickle
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from wdn_ld.experiments.RFLOMA.ablation_studies.design import ABLATION_LABELS
from wdn_ld.experiments.RFLOMA.ablation_studies.detectors import detect_variant
from wdn_ld.experiments.RFLOMA.ablation_studies.workflow import run_detection_variant
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    leakage_result_to_dict,
)
from wdn_ld.paths import (
    DETECTION,
    localization_result_output,
    output_directory,
    single_centroid_locations_output,
)

from .evaluation import (
    evaluate_locations,
    evaluate_zone,
    evaluation_inputs,
    save_case_score,
)
from .experiment_cases import CASES, LEGACY_CASE_ALIASES, ZONES, resolve_case_name
from .experiment_report import write_tables
from .rfloma_workflow import detect_full, localize_detections, run_rfloma


LOCATION_COLUMNS = ["alarm_time", "latest_leak_start_time", "x_center", "y_center"]


def assemble_single_centroid_table(positions, alarm_records):
    """Join localized positions with detection alarm time and start time by alarm_time."""
    required_positions = {"time", "x_center", "y_center"}
    if required_positions - set(positions.columns):
        raise ValueError("Position table must contain time, x_center, y_center")
    required_alarms = {"alarm_time", "latest_leak_start_time"}
    if required_alarms - set(alarm_records.columns):
        raise ValueError("alarm_records must contain alarm_time and latest_leak_start_time")

    alarms = alarm_records[["alarm_time", "latest_leak_start_time"]].copy()
    alarms["alarm_time"] = pd.to_datetime(alarms["alarm_time"])
    if alarms["alarm_time"].duplicated().any():
        raise ValueError("alarm_records contains duplicate alarm_time")
    positions = positions.copy()
    positions["time"] = pd.to_datetime(positions["time"])
    if positions["time"].duplicated().any():
        raise ValueError("Position table contains duplicate time")
    positions = positions.rename(columns={"time": "alarm_time"})
    merged = positions[["alarm_time", "x_center", "y_center"]].merge(
        alarms,
        on="alarm_time",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = merged["_merge"] != "both"
    if missing.any():
        bad = merged.loc[missing, "alarm_time"].tolist()
        raise ValueError(f"Position times missing from alarm_records: {bad}")
    merged = merged.drop(columns="_merge")[LOCATION_COLUMNS]
    merged = merged.sort_values("alarm_time").reset_index(drop=True)
    return merged


def write_single_centroid_locations(case, detection_results, locations):
    """Validate and atomically write one four-column CSV per localized zone."""
    written = {}
    for zone, positions in locations.items():
        if zone not in ZONES:
            raise ValueError(f"Unknown localization zone: {zone}")
        if zone not in detection_results:
            raise ValueError(f"Missing detection result for zone: {zone}")
        table = assemble_single_centroid_table(
            positions, detection_results[zone].alarm_records
        )
        if table["alarm_time"].duplicated().any() or not table["alarm_time"].is_monotonic_increasing:
            raise ValueError("alarm_time must be unique and sorted")
        if not np.isfinite(table[["x_center", "y_center"]].to_numpy(dtype=float)).all():
            raise ValueError("Coordinates must be finite")
        target = single_centroid_locations_output(zone, case.case_token)
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / target.name
            table.to_csv(staged, index=False)
            staged.replace(target)
        written[zone] = target
    return written


def run_scenario(
    DMA, fix_pressure, inp_file, leak_data,
    detection_name="detection", leak_location_file="leak_location",
    *, variant="full",
):
    """Run a custom single-zone legacy scenario for historical notebook reproduction."""
    result = detect_variant(fix_pressure, zone=DMA, variant=variant)
    payload = leakage_result_to_dict(
        result, network="ideal", period="2018_2019", variant=variant,
    )
    scenario_dir = output_directory(DETECTION, "scenario_results")
    with (scenario_dir / f"{detection_name}_{DMA}.pickle").open("wb") as stream:
        pickle.dump(payload, stream)
    evaluation = evaluation_inputs(inp_file, leak_data, "leak_demands.csv")
    detail = evaluate_zone(result.alarm_pressure_diff, evaluation, variant)
    with localization_result_output(f"{leak_location_file}_{DMA}.pickle").open("wb") as stream:
        pickle.dump(detail, stream)
    return result


def load_historical_alarm_pressure(case, source):
    """Read archived alarm-day pressures from legacy detection handoffs."""
    source = Path(source)
    pressures = {}
    for zone in ZONES:
        prefix = getattr(case, "legacy_prefix", case.prefix)
        path = source / f"{prefix}leak_identification_{zone}.pickle"
        if not path.is_file():
            raise FileNotFoundError(
                f"Case {case.prefix or 'baseline'} zone {zone}: missing historical alarm pressure {path}"
            )
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, tuple) or len(payload) < 3 or not isinstance(payload[2], pd.DataFrame):
            raise ValueError(f"Unexpected historical handoff format: {path}")
        pressures[zone] = payload[2]
    return pressures


def detect_case(name):
    """Run the detection stage for one configured experiment case."""
    case = CASES[resolve_case_name(name)]
    if case.variant == "full":
        return detect_full(case.network, case.period, save_results=True)
    return run_detection_variant(
        case.network, case.period, case.variant, save_results=True,
    )


def run_case(name, *, return_details=False):
    canonical = resolve_case_name(name)
    case = CASES[canonical]
    if return_details:
        detection_results = run_detection_variant(
            case.network, case.period, case.variant, return_details=True,
        )
        locations = localize_detections(detection_results, model_path=case.model_path)
    elif case.variant == "full":
        detection_results, locations = run_rfloma(
            case.network,
            case.period,
            model_path=case.model_path,
            save_results=True,
        )
    else:
        detection_results = detect_case(canonical)
        locations = localize_detections(detection_results, model_path=case.model_path)
    write_single_centroid_locations(case, detection_results, locations)
    result = evaluate_locations(case, locations)
    target = save_case_score(case, result)
    print(f"{canonical}: {result[-1]} -> {target}", flush=True)
    return result


def run_baseline():
    return run_case("baseline")


def run_transfer():
    return run_case("transfer")


def run_benchmark():
    return run_case("2019")


def run_ablation():
    return {name: run_case(name)[-1] for name in ABLATION_LABELS}


def run_experiments(selection):
    if selection not in {"ablation", "all"}:
        selection = resolve_case_name(selection)
    if selection in CASES:
        run_case(selection)
        return
    if selection == "ablation":
        scores = run_ablation()
    else:
        scores = {name: run_case(name)[-1] for name in CASES}
    write_tables(scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = (*CASES, *LEGACY_CASE_ALIASES, "ablation", "all")
    parser.add_argument("case", choices=choices, nargs="?", default="2019")
    run_experiments(parser.parse_args(argv).case)


if __name__ == "__main__":
    main()
