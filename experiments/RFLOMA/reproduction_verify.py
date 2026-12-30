"""Read-only post-run verification for the formal RFLOMA reproduction."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from wdn_ld import paths
from wdn_ld.experiments.RFLOMA.evaluation import (
    evaluation_inputs,
    get_leakage_center,
    read_locations_csv,
)
from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, ZONES

TARGETS_PATH = Path(__file__).resolve().with_name("reproduction_targets.json")
REFERENCE = Path(__file__).resolve().parents[2] / "tests/fixtures/rfloma_reproduction/reference.json"


class ReproductionVerificationError(RuntimeError):
    """Raised when a formal verification check does not pass."""


def _load_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def _active_score_path(case):
    return paths.output_directory(paths.DETECTION, "rfloma", create=False) / case.score_file


def _active_detection_path(case, zone):
    return paths.RUN_ROOT / paths.DETECTION_RESULTS / case.detection_file(zone)


def _active_locations_path(case, zone):
    return paths.RUN_ROOT / paths.LOCALIZATION_RESULTS / case.locations_file(zone)


def _reference_zone(case, zone):
    name = next(key for key, configured in CASES.items() if configured == case)
    return json.loads(REFERENCE.read_text(encoding="utf-8"))["cases"][name][zone]


def _date_list(index):
    return [pd.Timestamp(value) for value in index]


def _compare_alarm_dates(case, zone, errors, rows):
    active_path = _active_detection_path(case, zone)
    if not active_path.is_file():
        errors.append(f"Missing active detection result: {active_path}")
        return 0
    active = _load_pickle(active_path)
    active_alarm = active["alarm_pressure_diff"]
    reference = _reference_zone(case, zone)
    active_dates = _date_list(active_alarm.index)
    reference_dates = _date_list(reference["dates"])
    same = active_dates == reference_dates
    same_columns = list(active_alarm.columns) == reference["sensors"]
    if not same:
        errors.append(
            f"Alarm dates differ for {case.prefix or 'baseline'} {zone}: "
            f"missing={[str(d.date()) for d in sorted(set(reference_dates) - set(active_dates))]} "
            f"extra={[str(d.date()) for d in sorted(set(active_dates) - set(reference_dates))]}"
        )
    if not same_columns:
        errors.append(f"Alarm sensor columns differ for {case.prefix or 'baseline'} {zone}")
    rows.append({
        "case": case.prefix.rstrip("_") or "baseline",
        "zone": zone,
        "alarm_days": len(active_dates),
        "same_dates": same,
        "same_columns": same_columns,
    })
    return len(active_dates)


def _compare_positions(case, zone, errors, rows):
    active_path = _active_locations_path(case, zone)
    if not active_path.is_file():
        errors.append(f"Missing active localization CSV: {active_path}")
        return 0, 0.0
    active = read_locations_csv(active_path)
    reference = _reference_zone(case, zone)
    centers = pd.DataFrame(reference["positions"], columns=["time", "x_center", "y_center"])
    centers = centers.set_index("time")
    centers.index = pd.to_datetime(centers.index)
    active_index = pd.DatetimeIndex(active["time"])
    same_dates = active_index.equals(centers.index)
    if not same_dates:
        errors.append(
            f"Position dates differ for {case.prefix.rstrip('_') or 'baseline'} {zone}: "
            f"active={len(active_index)} reference={len(centers)}"
        )
    left = active[["x_center", "y_center"]].to_numpy(float)
    right = centers.loc[active_index, ["x_center", "y_center"]].to_numpy(float) if same_dates else np.empty((0, 2))
    deviations = np.linalg.norm(left - right, axis=1) if same_dates and len(left) else np.array([])
    max_deviation = float(deviations.max()) if len(deviations) else 0.0
    if not np.isfinite(deviations).all() or max_deviation > 1e-9:
        errors.append(
            f"Position deviation exceeds 1e-9 m for {case.prefix.rstrip('_') or 'baseline'} {zone}: {max_deviation}"
        )
    rows.append({
        "case": case.prefix.rstrip("_") or "baseline",
        "zone": zone,
        "position_days": len(active_index),
        "same_dates": same_dates,
        "max_planar_deviation_m": max_deviation,
    })
    return len(active_index), max_deviation


def _verify_paper_events(locations_by_case, errors, rows):
    tables = json.loads(REFERENCE.read_text(encoding="utf-8"))["events"]
    if len(tables) != 66:
        errors.append(f"Expected 66 paper event rows, parsed {len(tables)}")
    for case_name, offset in (("baseline", 0), ("transfer", 33)):
        case = CASES[case_name]
        locations = locations_by_case.get(case_name)
        if not locations:
            errors.append(f"Missing active locations for paper event case {case_name}")
            continue
        coords, event_info, _ = evaluation_inputs(
            case.model_path, case.events, case.demand_file
        )
        frames = []
        for zone in ZONES:
            table = get_leakage_center(
                locations[zone].set_index("time")[["x_center", "y_center"]],
                coords,
                event_info,
            )
            table["zone"] = zone
            frames.append(table)
        predictions = pd.concat(frames).sort_values("time", kind="stable")
        for line in tables[offset:offset + 33]:
            pipe, _, _, xy, dt, dist = [value.strip() for value in line]
            hit = predictions[predictions[pipe] < 300].head(1)
            passed = False
            if hit.empty:
                passed = dt == "-"
                rows.append({
                    "case": case_name,
                    "pipe": pipe,
                    "paper_detection_time": dt,
                    "paper_distance_m": dist,
                    "recomputed_date": None,
                    "zone": None,
                    "x": None,
                    "y": None,
                    "distance_m": None,
                    "passed": passed,
                })
                if not passed:
                    errors.append(f"Paper event not detected: {case_name} {pipe}")
                continue
            item = hit.iloc[0]
            date = str(item["time"].date())
            if dt != "-":
                x, y = map(float, xy.strip("()").split(","))
                passed = (
                    dt[:10] == date
                    and abs(item["x_center"] - x) < 1.0
                    and abs(item["y_center"] - y) < 1.0
                    and abs(item[pipe] - float(dist)) <= 0.005
                )
            rows.append({
                "case": case_name,
                "pipe": pipe,
                "paper_detection_time": dt,
                "paper_distance_m": dist,
                "recomputed_date": date,
                "zone": item["zone"],
                "x": float(item["x_center"]),
                "y": float(item["y_center"]),
                "distance_m": float(item[pipe]),
                "passed": passed,
            })
            if not passed:
                errors.append(f"Paper event mismatch: {case_name} {pipe} ({date})")


def _verify_reference_trees(reference_models, errors):
    reference_dir = Path(reference_models)
    checked = 0
    for zone in ("AB", "C"):
        source = reference_dir / f"PUMP_{zone}_model.pickle"
        active = paths.RUN_ROOT / paths.DETECTION_RESULTS / f"pump_response_model_{zone}.pickle"
        if not source.is_file() or not active.is_file():
            errors.append(f"Missing model for tree comparison: source={source} active={active}")
            continue
        original = _load_pickle(source)
        retrained = _load_pickle(active)
        if set(original) != set(retrained):
            errors.append(f"Sensor model names differ for {zone}")
        for sensor, original_model in original.items():
            if sensor not in retrained:
                errors.append(f"Missing retrained sensor model: {sensor}")
                continue
            new_model = retrained[sensor]
            if len(original_model.estimators_) != len(new_model.estimators_):
                errors.append(f"Tree count differs for {sensor}")
                continue
            for index, (old_tree, new_tree) in enumerate(
                zip(original_model.estimators_, new_model.estimators_)
            ):
                a, b = old_tree.tree_, new_tree.tree_
                fields = (
                    "feature", "threshold", "children_left", "children_right",
                    "value", "impurity", "n_node_samples", "weighted_n_node_samples",
                )
                if old_tree.random_state != new_tree.random_state or not all(
                    np.array_equal(getattr(a, field), getattr(b, field)) for field in fields
                ):
                    errors.append(f"Tree mismatch: {sensor} tree {index}")
                checked += 1
    return checked


def verify_reproduction(*, targets_path=None, reference_models=None, write_report=True):
    """Verify the current run against paper targets and read-only historical oracles."""
    targets_file = Path(targets_path) if targets_path is not None else TARGETS_PATH
    targets = json.loads(targets_file.read_text(encoding="utf-8"))
    tolerance = targets.get("tolerance", {})
    score_tolerance = float(tolerance.get("economic_score_eur", 1e-6))
    errors = []
    summary_cases = {}
    position_rows = []
    alarm_rows = []
    event_rows = []
    total_alarms = 0
    total_positions = 0
    max_deviation = 0.0
    locations_by_case = {}

    for name, case in CASES.items():
        score_path = _active_score_path(case)
        if not score_path.is_file():
            errors.append(f"Missing active score file: {score_path}")
            continue
        score = _load_pickle(score_path)[-1]
        case_positions = 0
        case_alarms = 0
        case_max_deviation = 0.0
        locations = {}
        for zone in ZONES:
            case_alarms += _compare_alarm_dates(case, zone, errors, alarm_rows)
            count, deviation = _compare_positions(case, zone, errors, position_rows)
            case_positions += count
            case_max_deviation = max(case_max_deviation, deviation)
            path = _active_locations_path(case, zone)
            if path.is_file():
                locations[zone] = read_locations_csv(path)
        locations_by_case[name] = locations
        target = targets["cases"].get(name, {})
        if int(score["tp"]) != int(target.get("tp", -1)):
            errors.append(f"{name}: TP {score['tp']} != {target.get('tp')}")
        if int(score["fp"]) != int(target.get("fp", -1)):
            errors.append(f"{name}: FP {score['fp']} != {target.get('fp')}")
        if int(score["total"]) != int(target.get("total", -1)):
            errors.append(f"{name}: total {score['total']} != {target.get('total')}")
        if "billable_alarms" in target and score["cost_r"] != 500 * target["billable_alarms"]:
            errors.append(f"{name}: inspection cost differs from billable alarm count")
        if case_positions != int(target.get("positions", -1)):
            errors.append(f"{name}: positions {case_positions} != {target.get('positions')}")
        if not np.isclose(score["S"], target["economic_score_eur"], atol=score_tolerance, rtol=0):
            errors.append(
                f"{name}: ES {score['S']} != {target.get('economic_score_eur')}"
            )
        summary_cases[name] = {
            "tp": int(score["tp"]),
            "fp": int(score["fp"]),
            "total": int(score["total"]),
            "positions": case_positions,
            "economic_score_eur": float(score["S"]),
            "max_planar_deviation_m": case_max_deviation,
        }
        total_alarms += case_alarms
        total_positions += case_positions
        max_deviation = max(max_deviation, case_max_deviation)

    expected_totals = targets.get("totals", {})
    if "alarm_days" in expected_totals and total_alarms != int(expected_totals["alarm_days"]):
        errors.append(f"Total alarm days {total_alarms} != {expected_totals['alarm_days']}")
    if "positions" in expected_totals and total_positions != int(expected_totals["positions"]):
        errors.append(f"Total positions {total_positions} != {expected_totals['positions']}")
    _verify_paper_events(locations_by_case, errors, event_rows)
    if len(event_rows) != int(expected_totals.get("paper_event_rows", 66)):
        errors.append(
            f"Paper event rows checked {len(event_rows)} != {expected_totals.get('paper_event_rows', 66)}"
        )
    tree_count = None
    if reference_models is not None:
        tree_count = _verify_reference_trees(reference_models, errors)
        if tree_count != 6600:
            errors.append(f"Expected 6600 reference trees, checked {tree_count}")
    summary = {
        "passed": not errors,
        "errors": errors,
        "run_root": str(paths.RUN_ROOT),
        "run_id": paths.RUN_ID,
        "cases": summary_cases,
        "total_alarm_days": total_alarms,
        "total_positions": total_positions,
        "max_planar_deviation_m": max_deviation,
        "paper_event_rows_checked": len(event_rows),
        "paper_event_rows_passed": sum(bool(row["passed"]) for row in event_rows),
        "reference_trees_checked": tree_count,
    }
    if write_report:
        report_dir = paths.output_directory(
            paths.DETECTION, "rfloma", "reproduction_verification", create=True
        )
        (report_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        if position_rows:
            pd.DataFrame(position_rows).to_csv(report_dir / "positions.csv", index=False)
        if alarm_rows:
            pd.DataFrame(alarm_rows).to_csv(report_dir / "alarms.csv", index=False)
        if event_rows:
            pd.DataFrame(event_rows).to_csv(report_dir / "events.csv", index=False)
    return summary
