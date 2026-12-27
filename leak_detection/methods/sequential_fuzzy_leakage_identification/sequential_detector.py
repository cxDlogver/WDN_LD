"""Sequential fuzzy leakage detection with baseline feedback records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.baseline_feedback import (
    apply_baseline_feedback,
)
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.fuzzy_inference import (
    LeakageFIS,
    compute_multiscale_features,
)

ZONE_SENSORS = {"AB": DMA_AB_sensors, "C": DMA_C_sensors}

SFLI_DEFAULTS = {
    "AB": {
        "leak_thresh": 0.20,
        "th_diff1": 0.25,
        "th_diff4": 0.01,
        "th_diff7": 0.20,
        "tolerate_noise": True,
        "noise_tolerance_days": 3,
        "min_leak_days_for_noise": 5,
    },
    "C": {
        "leak_thresh": 0.80,
        "th_diff1": 1.00,
        "th_diff4": 0.10,
        "th_diff7": 0.20,
        "tolerate_noise": True,
        "noise_tolerance_days": 3,
        "min_leak_days_for_noise": 5,
    },
}


def init_sfli_params(zone="AB"):
    """Return independent default SFLI parameters for a zone."""
    if zone not in SFLI_DEFAULTS:
        raise ValueError(f"Unknown SFLI zone: {zone}")
    return dict(SFLI_DEFAULTS[zone])


def resolve_sfli_params(zone="AB", overrides=None):
    """Merge overrides into zone defaults and validate every parameter."""
    params = init_sfli_params(zone)
    if overrides:
        unknown = set(overrides) - set(params)
        if unknown:
            raise KeyError(f"Unknown SFLI parameters for zone {zone}: {sorted(unknown)}")
        params.update(overrides)
    for key in ("leak_thresh", "th_diff1", "th_diff4", "th_diff7"):
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a positive number")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
    if not isinstance(params["tolerate_noise"], (bool, np.bool_)):
        raise ValueError("tolerate_noise must be a boolean")
    for key in ("noise_tolerance_days", "min_leak_days_for_noise"):
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    return params


@dataclass
class SensorDetectionState:
    previous_fuzzy_state: str | None = None
    in_leak: bool = False
    leak_start_time: pd.Timestamp | None = None
    negative_pressure: float = 0.0
    accumulated_leak_pressure: float = 0.0
    leak_days: int = 0
    consecutive_noise_days: int = 0

    def reset(self, *, keep_leak_days=False):
        self.in_leak = False
        self.leak_start_time = None
        self.accumulated_leak_pressure = 0.0
        if not keep_leak_days:
            self.leak_days = 0
        self.consecutive_noise_days = 0


@dataclass
class BaselineFeedbackRequest:
    feedback_type: str | None = None
    start_time: pd.Timestamp | None = None
    required: bool = False

    def update(self, feedback_type, start_time):
        if not self.required:
            self.start_time = start_time
            self.required = True
        elif start_time is not None and (self.start_time is None or start_time < self.start_time):
            self.start_time = start_time
        self.feedback_type = feedback_type

    def clear(self):
        self.feedback_type = None
        self.start_time = None
        self.required = False


@dataclass
class LeakageDetectionDetails:
    daily_pressure_diff: pd.DataFrame
    working_pressure_diff: pd.DataFrame
    baseline_offset: pd.DataFrame
    sensor_detection_records: dict
    fuzzy_inference_records: dict
    fuzzy_rule_scores: dict
    baseline_feedback_records: pd.DataFrame


@dataclass
class LeakageDetectionResult:
    zone: str
    sfli_params: dict
    leak_start_records: pd.DataFrame
    alarm_records: pd.DataFrame
    detection_pressure_diff: pd.DataFrame
    alarm_pressure_diff: pd.DataFrame
    details: LeakageDetectionDetails | None = None


def _record_baseline_feedback(sensor_detection_records, sensors, feedback_start_time,
                              feedback_time, feedback_type, feedback_values, record_rows):
    """Mark the feedback interval and append per-sensor feedback records."""
    rng = pd.date_range(start=feedback_start_time, end=feedback_time, freq="D")
    for sensor in sensors:
        for day in rng:
            records = sensor_detection_records[sensor]
            if day not in records.index:
                placeholder = records.iloc[[-1]].copy()
                placeholder.index = [day]
                sensor_detection_records[sensor] = pd.concat([records, placeholder])
            sensor_detection_records[sensor].at[day, "baseline_feedback_flag"] = True
        record_rows.append({
            "feedback_time": feedback_time,
            "feedback_start_time": feedback_start_time,
            "feedback_type": feedback_type,
            "sensor": sensor,
            "baseline_feedback_value": float(feedback_values.loc[sensor]),
        })


def leakage_result_to_dict(result, *, network, period, variant="full", include_details=False):
    """Serialize a detection result as a plain dictionary for persistence."""
    payload = {
        "zone": result.zone,
        "network": network,
        "period": period,
        "variant": variant,
        "sfli_params": dict(result.sfli_params),
        "leak_start_records": result.leak_start_records,
        "alarm_records": result.alarm_records,
        "detection_pressure_diff": result.detection_pressure_diff,
        "alarm_pressure_diff": result.alarm_pressure_diff,
    }
    if include_details:
        details = result.details
        payload["details"] = None if details is None else {
            "daily_pressure_diff": details.daily_pressure_diff,
            "working_pressure_diff": details.working_pressure_diff,
            "baseline_offset": details.baseline_offset,
            "sensor_detection_records": details.sensor_detection_records,
            "fuzzy_inference_records": details.fuzzy_inference_records,
            "fuzzy_rule_scores": details.fuzzy_rule_scores,
            "baseline_feedback_records": details.baseline_feedback_records,
        }
    return payload


def collect_leak_detection_times(sensor_detection_records):
    """Aggregate leak-start and alarm flags into date-level records."""
    leak_records = []
    alarm_records = []
    for sensor, df in sensor_detection_records.items():
        if not isinstance(df.index, pd.DatetimeIndex):
            continue
        if "leak_start_flag" in df.columns:
            leak_times = df.index[df["leak_start_flag"] == True]  # noqa: E712
            leak_records.extend([(t, sensor) for t in leak_times])
        if "alarm_flag" in df.columns:
            alarm_times = df.index[df["alarm_flag"] == True]  # noqa: E712
            alarm_records.extend([(t, sensor) for t in alarm_times])

    leak_df = pd.DataFrame(leak_records, columns=["leak_start_time", "sensor"])
    alarm_df = pd.DataFrame(alarm_records, columns=["alarm_time", "sensor"])
    if leak_df.empty:
        leak_start_records = pd.DataFrame(columns=["leak_start_time", "sensors"])
    else:
        leak_start_records = (
            leak_df.groupby("leak_start_time")["sensor"].apply(list)
            .reset_index().rename(columns={"sensor": "sensors"})
            .sort_values("leak_start_time").reset_index(drop=True)
        )
    if alarm_df.empty:
        alarm_level = pd.DataFrame(columns=["alarm_time", "sensors"])
    else:
        alarm_level = (
            alarm_df.groupby("alarm_time")["sensor"].apply(list)
            .reset_index().rename(columns={"sensor": "sensors"})
            .sort_values("alarm_time").reset_index(drop=True)
        )
    sensor_leak_dict = {}
    for _, row in leak_start_records.iterrows():
        for sensor in row["sensors"]:
            sensor_leak_dict.setdefault(sensor, []).append(row["leak_start_time"])
    for sensor in sensor_leak_dict:
        sensor_leak_dict[sensor] = sorted(sensor_leak_dict[sensor])
    latest_starts = []
    for _, row in alarm_level.iterrows():
        alarm_time = row["alarm_time"]
        candidates = []
        for sensor in row["sensors"]:
            valid = [t for t in sensor_leak_dict.get(sensor, []) if t <= alarm_time]
            if valid:
                candidates.append(max(valid))
        latest_starts.append(max(candidates) if candidates else pd.NaT)
    alarm_records_df = alarm_level.copy()
    alarm_records_df["latest_leak_start_time"] = latest_starts
    return leak_start_records, alarm_records_df


def detect_leakage(input_pressure_diff, zone="AB", *, params=None, sensors=None,
                   return_details=False):
    """Run sequential fuzzy leakage detection for one zone."""
    if zone not in ZONE_SENSORS:
        raise ValueError(f"Unknown SFLI zone: {zone}")
    if not isinstance(input_pressure_diff, pd.DataFrame):
        raise TypeError("input_pressure_diff must be a pandas DataFrame")
    if not isinstance(input_pressure_diff.index, pd.DatetimeIndex):
        raise TypeError("input_pressure_diff must have a DatetimeIndex")
    sfli_params = resolve_sfli_params(zone, params)
    if sensors is None:
        sensors = ZONE_SENSORS[zone]
    sensors = list(sensors)

    daily_pressure_diff = input_pressure_diff.resample("D").mean()
    working_pressure_diff = daily_pressure_diff.copy()
    detection_pressure_diff = pd.DataFrame(
        index=daily_pressure_diff.index,
        columns=daily_pressure_diff.columns,
        dtype=float,
    )
    baseline_offset = pd.DataFrame(
        0.0, index=daily_pressure_diff.index, columns=daily_pressure_diff.columns
    )
    sensor_detection_records = {sensor: pd.DataFrame() for sensor in sensors}
    fuzzy_inference_records = {sensor: [] for sensor in sensors}
    fuzzy_rule_scores = {sensor: [] for sensor in sensors}
    feedback_record_rows = []

    leak_thresh = sfli_params["leak_thresh"]
    toler_noise = sfli_params["tolerate_noise"]
    noise_tolerance_days = sfli_params["noise_tolerance_days"]
    min_leak_days_for_noise = sfli_params["min_leak_days_for_noise"]
    fis = LeakageFIS(
        sfli_params["th_diff1"],
        sfli_params["th_diff4"],
        sfli_params["th_diff7"],
    )
    sensor_states = {sensor: SensorDetectionState() for sensor in sensors}

    def mark_leak(sensor, at_time, current_day):
        records = sensor_detection_records[sensor]
        if at_time not in records.index:
            placeholder = records.iloc[[-1]].copy()
            placeholder.index = [at_time]
            sensor_detection_records[sensor] = pd.concat([records, placeholder])
        sensor_detection_records[sensor].at[at_time, "leak_start_flag"] = True
        sensor_detection_records[sensor].at[current_day, "alarm_flag"] = True

    for current_day in working_pressure_diff.index:
        day_result = working_pressure_diff.loc[current_day].to_frame().T
        day_result.index = [current_day]
        feedback_request = BaselineFeedbackRequest()
        start_day = current_day - pd.Timedelta(days=7)
        recent_days = working_pressure_diff.loc[
            max(start_day, working_pressure_diff.index[0]):current_day + pd.Timedelta(days=1)
        ]
        previous_day = max(current_day - pd.Timedelta(days=1), daily_pressure_diff.index[0])

        for sensor in sensors:
            sensor_pressure_window = recent_days[sensor].ffill().fillna(0)
            features = compute_multiscale_features(sensor_pressure_window)
            if current_day in features.index:
                if return_details:
                    today_fis, inference_today, rules_today = fis.evaluate_series(
                        daily_pressure_diff.loc[previous_day, sensor],
                        features.loc[[current_day], ["diff_1d", "diff_4d", "diff_7d"]],
                        collect_details=True,
                    )
                else:
                    today_fis = fis.evaluate_series(
                        daily_pressure_diff.loc[previous_day, sensor],
                        features.loc[[current_day], ["diff_1d", "diff_4d", "diff_7d"]],
                    )
                if sensor_detection_records[sensor].empty:
                    sensor_detection_records[sensor] = today_fis.copy()
                    for field in [
                        "accumulated_leak_pressure", "leak_days", "leak_start_flag",
                        "baseline_feedback_flag", "alarm_flag",
                    ]:
                        sensor_detection_records[sensor][field] = (
                            np.nan if field in {"accumulated_leak_pressure", "leak_days"} else False
                        )
                else:
                    sensor_detection_records[sensor] = pd.concat([
                        sensor_detection_records[sensor],
                        today_fis[~today_fis.index.isin(sensor_detection_records[sensor].index)],
                    ])
                    for field in [
                        "accumulated_leak_pressure", "leak_days", "leak_start_flag",
                        "baseline_feedback_flag", "alarm_flag",
                    ]:
                        if field not in sensor_detection_records[sensor].columns:
                            sensor_detection_records[sensor][field] = (
                                np.nan if field in {"accumulated_leak_pressure", "leak_days"} else False
                            )
                if return_details:
                    fuzzy_inference_records[sensor].append(inference_today)
                    fuzzy_rule_scores[sensor].append(rules_today)

                sensor_state = sensor_states[sensor]
                current_fuzzy_state = (
                    str(today_fis["state"].iloc[0]) if "state" in today_fis.columns else None
                )
                sensor_state.negative_pressure = min(0, day_result.loc[current_day, sensor])
                if sensor_state.negative_pressure < -leak_thresh:
                    feedback_request.update("Neg", current_day)

                if current_fuzzy_state == "Leak":
                    if not sensor_state.in_leak:
                        sensor_state.in_leak = True
                        sensor_state.leak_start_time = current_day
                        sensor_state.accumulated_leak_pressure = max(
                            0, day_result.loc[current_day, sensor]
                        )
                        sensor_state.leak_days = 1
                    else:
                        sensor_state.accumulated_leak_pressure = max(
                            0,
                            sensor_state.accumulated_leak_pressure
                            + day_result.loc[current_day, sensor],
                        )
                        sensor_state.leak_days += 1
                    sensor_state.consecutive_noise_days = 0
                elif current_fuzzy_state == "Noise":
                    if (toler_noise and sensor_state.in_leak
                            and sensor_state.leak_days >= min_leak_days_for_noise):
                        sensor_state.consecutive_noise_days += 1
                        if sensor_state.consecutive_noise_days <= noise_tolerance_days:
                            sensor_state.accumulated_leak_pressure = max(
                                0,
                                sensor_state.accumulated_leak_pressure
                                + day_result.loc[current_day, sensor],
                            )
                            sensor_detection_records[sensor].at[current_day, "state"] = "Leak"
                        else:
                            if sensor_state.accumulated_leak_pressure < leak_thresh:
                                sensor_state.reset()
                    else:
                        if sensor_state.in_leak:
                            if sensor_state.accumulated_leak_pressure < leak_thresh:
                                sensor_state.reset()
                elif current_fuzzy_state == "End":
                    feedback_request.update("End", current_day)

                sensor_detection_records[sensor].at[
                    current_day, "accumulated_leak_pressure"
                ] = sensor_state.accumulated_leak_pressure
                sensor_detection_records[sensor].at[current_day, "leak_days"] = sensor_state.leak_days

                if sensor_state.accumulated_leak_pressure >= leak_thresh:
                    mark_leak(sensor, sensor_state.leak_start_time, current_day)
                    feedback_request.update("Leak", sensor_state.leak_start_time)

                sensor_state.previous_fuzzy_state = current_fuzzy_state

        detection_pressure_diff.loc[current_day] = working_pressure_diff.loc[current_day]
        if feedback_request.required:
            feedback_values = pd.Series(0.0, index=pd.Index(sensors), dtype=float)
            if (feedback_request.feedback_type in {"Leak", "End"}
                    or (feedback_request.feedback_type == "Neg"
                        and working_pressure_diff.loc[current_day, sensors].min() < 0)):
                # Records are prepared before the pressure update to mirror the legacy order.
                _record_baseline_feedback(
                    sensor_detection_records, sensors, feedback_request.start_time,
                    current_day, feedback_request.feedback_type, feedback_values,
                    feedback_record_rows,
                )
                feedback_values = apply_baseline_feedback(
                    working_pressure_diff, baseline_offset, sensors,
                    current_day, feedback_request.feedback_type,
                )
                feedback_record_rows[-len(sensors):] = [
                    {**row, "baseline_feedback_value": float(feedback_values.loc[row["sensor"]])}
                    for row in feedback_record_rows[-len(sensors):]
                ]
            else:
                # Neg request with no negative pressure still marks the interval/records.
                _record_baseline_feedback(
                    sensor_detection_records, sensors, feedback_request.start_time,
                    current_day, feedback_request.feedback_type, feedback_values,
                    feedback_record_rows,
                )
            if feedback_request.feedback_type == "Leak":
                for sensor in sensors:
                    sensor_states[sensor].reset(keep_leak_days=True)

    leak_start_records, alarm_records = collect_leak_detection_times(sensor_detection_records)
    alarm_times = list(alarm_records["alarm_time"]) if not alarm_records.empty else []
    if alarm_times:
        alarm_pressure_diff = detection_pressure_diff.loc[alarm_times, sensors].astype(float)
    else:
        alarm_pressure_diff = pd.DataFrame(columns=sensors, dtype=float)
    feedback_records = pd.DataFrame(
        feedback_record_rows,
        columns=[
            "feedback_time", "feedback_start_time", "feedback_type",
            "sensor", "baseline_feedback_value",
        ],
    )
    details = None
    if return_details:
        def _concat_inference(parts):
            nonempty = [p for p in parts if p is not None and not p.empty]
            if not nonempty:
                return pd.DataFrame()
            return pd.concat(nonempty).sort_index()

        def _concat_rules(parts):
            nonempty = [p for p in parts if p is not None and not p.empty]
            if not nonempty:
                return pd.DataFrame(columns=fis.rule_columns)
            return pd.concat(nonempty).sort_index()

        details = LeakageDetectionDetails(
            daily_pressure_diff=daily_pressure_diff,
            working_pressure_diff=working_pressure_diff,
            baseline_offset=baseline_offset,
            sensor_detection_records=sensor_detection_records,
            fuzzy_inference_records={
                sensor: _concat_inference(parts)
                for sensor, parts in fuzzy_inference_records.items()
            },
            fuzzy_rule_scores={
                sensor: _concat_rules(parts)
                for sensor, parts in fuzzy_rule_scores.items()
            },
            baseline_feedback_records=feedback_records,
        )
    return LeakageDetectionResult(
        zone=zone,
        sfli_params=sfli_params,
        leak_start_records=leak_start_records,
        alarm_records=alarm_records,
        detection_pressure_diff=detection_pressure_diff,
        alarm_pressure_diff=alarm_pressure_diff,
        details=details,
    )
