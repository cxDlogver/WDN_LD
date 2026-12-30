"""Read-only comparisons for RFLOMA paper reproduction audits.

The archived handoff tuples and paper score archives are treated as an oracle:
nothing in this module writes into historical archives or feeds historical
pressure back into production detection.
"""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from wdn_ld.experiments.RFLOMA.experiment_cases import CASES, LEGACY_CASE_ALIASES, ZONES, resolve_case_name


def load_historical_handoff(case, source, zone):
    """Read one legacy handoff tuple (states, detection_pressure, alarm_pressure, alarms)."""
    source = Path(source)
    prefix = getattr(case, "legacy_prefix", case.prefix)
    path = source / f"{prefix}leak_identification_{zone}.pickle"
    if not path.is_file():
        raise FileNotFoundError(f"Missing historical handoff: {path}")
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, tuple) or len(payload) != 4:
        raise ValueError(f"Unexpected historical handoff tuple: {path}")
    states, detection_pressure, alarm_pressure, alarms = payload
    if not isinstance(states, dict) or not isinstance(detection_pressure, pd.DataFrame):
        raise ValueError(f"Unexpected historical handoff content: {path}")
    return {
        "states": states,
        "detection_pressure": detection_pressure,
        "alarm_pressure": alarm_pressure,
        "alarms": alarms,
    }


def reconstruct_daily_input(handoff, sensors):
    """Recover the clean daily pressure input stored as each sensor's origin_data.

    The legacy detector passed the previous day's clean daily pressure as
    origin_data. Shifting by date recovers the clean daily series.
    """
    states = handoff["states"]
    reconstructed = {}
    for sensor in sensors:
        origin = states[sensor]["origin_data"].astype(float)
        values = origin.shift(-1)
        values.iloc[0] = origin.iloc[0]
        reconstructed[sensor] = values
    frame = pd.DataFrame(reconstructed)
    frame.index = pd.DatetimeIndex(frame.index)
    return frame


def compare_daily_tables(expected, actual, *, atol=1e-9):
    """Compare two daily sensor tables on their common dates and columns."""
    columns = [column for column in expected.columns if column in actual.columns]
    dates = expected.index.intersection(actual.index)
    if not columns or len(dates) == 0:
        raise ValueError("Compared tables share no columns or dates")
    left = expected.loc[dates, columns].astype(float)
    right = actual.loc[dates, columns].astype(float)
    diff = (left - right).abs()
    stacked = diff.stack()
    max_date = diff.max(axis=1).idxmax()
    first_dates = diff.max(axis=1)
    first_date = first_dates[first_dates > atol].index[0] if (first_dates > atol).any() else None
    return {
        "rows": int(len(dates)),
        "columns": len(columns),
        "max_abs_diff": float(diff.max().max()),
        "mean_abs_diff": float(stacked.mean()),
        "first_diff_date": None if first_date is None else str(pd.Timestamp(first_date).date()),
        "max_diff_date": str(pd.Timestamp(max_date).date()),
        "within_atol": bool((diff <= atol).all().all()),
        "per_sensor_max": {key: float(value) for key, value in diff.max().items()},
    }


def compare_historical_with_current(handoff, current_result, zone, *, daily_input=None, atol=1e-9):
    """Compare a historical handoff against a current LeakageDetectionResult."""
    if current_result.details is None:
        raise ValueError("Current detection result must be created with return_details=True")
    sensors = list(current_result.alarm_pressure_diff.columns)
    details = current_result.details
    historical_alarms = handoff["alarms"]
    expected_dates = [pd.Timestamp(value) for value in historical_alarms["time"]]
    actual_dates = [pd.Timestamp(value) for value in current_result.alarm_records["alarm_time"]]
    report = {
        "zone": zone,
        "expected_alarm_count": len(expected_dates),
        "actual_alarm_count": len(actual_dates),
        "alarm_dates_equal": expected_dates == actual_dates,
        "missing_alarm_dates": [str(value.date()) for value in sorted(set(expected_dates) - set(actual_dates))],
        "extra_alarm_dates": [str(value.date()) for value in sorted(set(actual_dates) - set(expected_dates))],
    }
    if daily_input is not None:
        report["current_vs_reconstructed_input"] = compare_daily_tables(
            daily_input, details.daily_pressure_diff[sensors], atol=atol
        )
    report["current_detection_vs_historical_detection"] = compare_daily_tables(
        handoff["detection_pressure"][sensors], details.detection_pressure_diff[sensors], atol=atol
    )
    state_diffs = {}
    for sensor in sensors:
        if sensor not in handoff["states"] or sensor not in details.sensor_detection_records:
            continue
        old = handoff["states"][sensor]
        new = details.sensor_detection_records[sensor]
        common = old.index.intersection(new.index)
        if common.empty:
            continue
        old_flag = "detection_flag" if "detection_flag" in old.columns else "alarm_flag"
        new_flag = "alarm_flag" if "alarm_flag" in new.columns else "detection_flag"
        old_alarm = old.loc[common, old_flag].fillna(False).astype(bool)
        new_alarm = new.loc[common, new_flag].fillna(False).astype(bool)
        mask = old_alarm.to_numpy() != new_alarm.to_numpy()
        if mask.any():
            dates = common[mask]
            state_diffs[sensor] = {
                "count": int(mask.sum()),
                "first": str(pd.Timestamp(dates[0]).date()),
                "dates": [str(pd.Timestamp(value).date()) for value in dates[:10]],
            }
    report["alarm_flag_diffs_by_sensor"] = state_diffs
    return report


def compare_score_records(expected, actual, *, atol=1e-6):
    """Compare scalar score fields from target manifests or score tuples."""
    fields = ("tp", "fp", "total", "S")
    diffs = {}
    for field in fields:
        if field in expected and field in actual:
            diffs[field] = float(actual[field]) - float(expected[field])
    return {
        "diffs": diffs,
        "matches": all(abs(value) <= atol for value in diffs.values()),
    }


def _serialize_report(report):
    return json.loads(json.dumps(report, ensure_ascii=False, default=str))


def run_historical_audit(case_name, handoff_dir, output_dir=None):
    """Audit historical oracle files for one case and optionally write JSON."""
    canonical = resolve_case_name(case_name)
    case = CASES[canonical]
    report = {"case": canonical, "zones": {}}
    for zone in ZONES:
        handoff = load_historical_handoff(case, handoff_dir, zone)
        sensors = list(handoff["alarm_pressure"].columns)
        daily_input = reconstruct_daily_input(handoff, sensors)
        report["zones"][zone] = {
            "alarm_count": int(len(handoff["alarm_pressure"])),
            "alarm_first": str(pd.Timestamp(handoff["alarm_pressure"].index[0]).date())
            if len(handoff["alarm_pressure"]) else None,
            "alarm_last": str(pd.Timestamp(handoff["alarm_pressure"].index[-1]).date())
            if len(handoff["alarm_pressure"]) else None,
            "daily_input_shape": list(daily_input.shape),
            "daily_input_max": float(daily_input.abs().max().max()),
        }
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        target = output / f"{canonical}_oracle.json"
        target.write_text(json.dumps(_serialize_report(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *LEGACY_CASE_ALIASES), default="baseline")
    parser.add_argument(
        "--handoff-dir",
        type=Path,
        default=Path("leak_detection/results/historical/detection_to_localization"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_historical_audit(args.case, args.handoff_dir, args.output_dir)
    print(json.dumps(_serialize_report(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
