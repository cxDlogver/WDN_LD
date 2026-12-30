"""Evaluate RFLOMA localization results and retain legacy detail compatibility."""

import pickle
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

from wdn_ld.experiments.evaluation.economic_score import calculate_economic_value
from wdn_ld.experiments.evaluation.event_matching import generate_detection_correction
from wdn_ld.experiments.evaluation.spatial_validation import get_leakage_center
from wdn_ld.leak_localization.methods.geometry import get_coordinate
from wdn_ld.leak_localization.methods.single_centroid import (
    PipeResponseMatcher,
    localize_zone_details,
    resolve_single_centroid_params,
)
from wdn_ld.paths import (
    detection_result_output,
    leakage_detection_input,
    localization_result_output,
    prepared_input,
    resolve_detection_variant,
    single_centroid_locations_input,
)

from .experiment_cases import CASES, ZONES, resolve_case_name


CSV_COLUMNS = ["alarm_time", "latest_leak_start_time", "x_center", "y_center"]


def _case_label(case):
    for name, item in CASES.items():
        if item == case:
            return name
    return str(case)


def evaluation_inputs(inp_file, events, demand_file):
    coords = get_coordinate(wntr.network.WaterNetworkModel(str(inp_file)))
    event_info = pd.DataFrame(events, columns=["linkID", "startTime", "endTime"])
    event_info = event_info.join(coords, on="linkID")
    for col in ("startTime", "endTime"):
        event_info[col] = pd.to_datetime(event_info[col]).dt.normalize()
    return coords, event_info, pd.read_csv(prepared_input(demand_file))


def score_zones(centers_by_zone, event_info, demands):
    # AB claims each event first across the two zone results, as in the paper evaluation.
    tables = []
    total = None
    for centers in centers_by_zone:
        corrections, remaining_events = generate_detection_correction(centers, event_info)
        score = calculate_economic_value(corrections, centers, event_info, demands)
        tables.append(corrections)
        if total is None:
            total = score.copy()
        else:
            for metric in ("S", "cost_w", "cost_r", "tp", "fp"):
                total[metric] += score[metric]
        event_info = remaining_events
    return (*tables, total)


def _center_input_for_scoring(frame, zone):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Locations for zone {zone} must be a pandas DataFrame")
    missing = {"x_center", "y_center"} - set(frame.columns)
    if missing:
        raise ValueError(f"Locations for zone {zone} are missing columns: {sorted(missing)}")
    if "time" in frame.columns:
        time_column = "time"
    elif "alarm_time" in frame.columns:
        time_column = "alarm_time"
    else:
        raise ValueError(f"Locations for zone {zone} must contain time or alarm_time")
    if frame.empty:
        return pd.DataFrame(
            {"x_center": pd.Series(dtype=float), "y_center": pd.Series(dtype=float)},
            index=pd.DatetimeIndex([], name="time"),
        )
    times = pd.to_datetime(frame[time_column])
    if times.isna().any():
        raise ValueError(f"Locations for zone {zone} contain missing alarm times")
    frame = frame.copy()
    frame[time_column] = times
    if frame[time_column].duplicated().any():
        raise ValueError(f"Locations for zone {zone} contain duplicate alarm times")
    return frame.set_index(time_column)[["x_center", "y_center"]].astype(float).rename_axis("time")


def evaluate_locations(case, locations):
    """Turn in-memory three-column locations into spatial validation and scores."""
    if not isinstance(locations, Mapping):
        raise TypeError("locations must be a mapping of zone to DataFrame")
    missing = [zone for zone in ZONES if zone not in locations]
    if missing:
        raise ValueError(f"Missing localization results for zones: {missing}")
    coords, event_info, demands = evaluation_inputs(case.model_path, case.events, case.demand_file)
    centers_by_zone = []
    for zone in ZONES:
        center_input = _center_input_for_scoring(locations[zone], zone)
        centers_by_zone.append(
            get_leakage_center(center_input, coords, event_info, distance_thresh=300.0)
        )
    return score_zones(centers_by_zone, event_info, demands)


def read_locations_csv(path):
    """Validate a four-column localization CSV and return time, x and y columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing localization CSV: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != CSV_COLUMNS:
        raise ValueError(f"Expected columns {CSV_COLUMNS}, got {list(frame.columns)} in {path}")
    if frame.empty:
        return pd.DataFrame({
            "time": pd.Series(dtype="datetime64[ns]"),
            "x_center": pd.Series(dtype=float),
            "y_center": pd.Series(dtype=float),
        })
    try:
        alarm_time = pd.to_datetime(frame["alarm_time"], errors="raise")
        pd.to_datetime(frame["latest_leak_start_time"], errors="raise")
        x_center = pd.to_numeric(frame["x_center"], errors="raise").astype(float)
        y_center = pd.to_numeric(frame["y_center"], errors="raise").astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid localization values in {path}: {error}") from error
    if alarm_time.isna().any():
        raise ValueError(f"Localization CSV has missing alarm_time: {path}")
    if alarm_time.duplicated().any() or not alarm_time.is_monotonic_increasing:
        raise ValueError(f"alarm_time must be unique and increasing: {path}")
    if not np.isfinite(np.column_stack([x_center.to_numpy(), y_center.to_numpy()])).all():
        raise ValueError(f"Localization coordinates must be finite: {path}")
    return pd.DataFrame({"time": alarm_time, "x_center": x_center, "y_center": y_center})


def read_location_table(path):
    """Read validated spatial-validation centers from a legacy detail tuple."""
    path = Path(path)
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, tuple) or len(payload) < 3:
        raise ValueError(f"Legacy localization detail must be a tuple with spatial table: {path}")
    centers = payload[-3]
    if not isinstance(centers, pd.DataFrame):
        raise ValueError(f"Legacy spatial validation table must be a DataFrame: {path}")
    centers = centers.copy()
    if "time" not in centers.columns:
        centers = centers.rename_axis("time").reset_index()
    centers = centers.reset_index(drop=True)
    required = {"time", "pipe", "distance"}
    missing = required - set(centers.columns)
    if missing:
        raise ValueError(f"Legacy spatial table is missing columns {sorted(missing)}: {path}")
    for pipes in centers["pipe"].dropna():
        if isinstance(pipes, (list, tuple, set, np.ndarray)):
            missing_pipes = [pipe for pipe in pipes if pipe not in centers.columns]
            if missing_pipes:
                raise ValueError(
                    f"Legacy spatial table is missing per-pipe distance columns {missing_pipes}: {path}"
                )
    return centers


def _location_detail_path(case, source, zone):
    names = [case.location_file(zone)]
    legacy = getattr(case, "legacy_location_file", None)
    if legacy is not None:
        legacy_name = legacy(zone)
        if legacy_name not in names:
            names.append(legacy_name)
    for name in names:
        path = source / name
        if path.is_file():
            return path
    return source / names[0]


def rescore_case(case, source, *, from_csv=False):
    """Rescore one case from either four-column CSV files or legacy detail tuples."""
    if isinstance(case, str):
        case = CASES[resolve_case_name(case)]
    source = Path(source)
    if from_csv:
        fallback_tokens = ()
        legacy_token = getattr(case, "legacy_case_token", "")
        if legacy_token and legacy_token != case.case_token:
            fallback_tokens = (legacy_token,)
        locations = {}
        for zone in ZONES:
            path = single_centroid_locations_input(
                zone, case.case_token, source_dir=source, fallback_tokens=fallback_tokens
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Case {_case_label(case)} zone {zone}: missing localization CSV {path}"
                )
            locations[zone] = read_locations_csv(path)
        return evaluate_locations(case, locations)
    centers_by_zone = []
    for zone in ZONES:
        path = _location_detail_path(case, source, zone)
        if not path.is_file():
            raise FileNotFoundError(
                f"Case {_case_label(case)} zone {zone}: missing legacy localization detail {path}"
            )
        centers_by_zone.append(read_location_table(path))
    _, event_info, demands = evaluation_inputs(case.model_path, case.events, case.demand_file)
    return score_zones(centers_by_zone, event_info, demands)


def save_case_score(case, result):
    """Write one combined experiment score tuple and return its path."""
    target = detection_result_output(case.score_file)
    with target.open("wb") as stream:
        pickle.dump(result, stream)
    return target


def evaluate_zone(alarm_pressure, evaluation, variant):
    variant = resolve_detection_variant(variant)
    coords, event_info, demands = evaluation
    params = resolve_single_centroid_params()
    sensor_template = pd.read_pickle(prepared_input("pipe_response_membership.pickle"))
    matcher = PipeResponseMatcher(sensor_template, k=params["k"])
    pipe_probabilities, centroids = localize_zone_details(
        alarm_pressure, coords, matcher, params
    )
    centers = get_leakage_center(centroids, coords, event_info, distance_thresh=300.0)
    corrections, _ = generate_detection_correction(centers, event_info)
    score = calculate_economic_value(corrections, centers, event_info, demands)
    detail = (centroids, centers, corrections, score)
    return detail if variant == "no-noise-tolerance" else (pipe_probabilities, *detail)


def evaluate_case(name):
    canonical = resolve_case_name(name)
    case = CASES[canonical]
    detection_files = [
        leakage_detection_input(case.network, case.period, case.variant, zone)
        for zone in ZONES
    ]
    missing = [path for path in detection_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Run 'python -m wdn_ld.leak_detection.methods sfli {canonical}' with the same WDN_RUN_ID first. "
            f"Missing {', '.join(str(path) for path in missing)}."
        )

    evaluation = evaluation_inputs(case.model_path, case.events, case.demand_file)
    centers = []
    for zone, detection_file in zip(ZONES, detection_files):
        with detection_file.open("rb") as stream:
            detection = pickle.load(stream)
        detail = evaluate_zone(detection["alarm_pressure_diff"], evaluation, case.variant)
        centers.append(detail[-3])
        with localization_result_output(case.location_file(zone)).open("wb") as stream:
            pickle.dump(detail, stream)

    _, events, demands = evaluation
    result = score_zones(centers, events, demands)
    target = save_case_score(case, result)
    print(f"{canonical}: {result[-1]} -> {target}", flush=True)
    return result
