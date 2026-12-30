import numpy as np
import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.sequential_detector import (
    LeakageDetectionDetails,
    LeakageDetectionResult,
    collect_leak_detection_times,
    detect_leakage,
    resolve_sfli_params,
)
from wdn_ld.paths import resolve_detection_variant

ZONE_SENSORS = {"AB": DMA_AB_sensors, "C": DMA_C_sensors}


def run_no_noise_tolerance(input_pressure_diff, zone="AB", *, params=None, sensors=None,
                          return_details=False):
    """Disable short Noise intervals within a continuing Leak state."""
    resolved = resolve_sfli_params(zone, params)
    resolved["tolerate_noise"] = False
    return detect_leakage(
        input_pressure_diff,
        zone=zone,
        params=resolved,
        sensors=sensors,
        return_details=return_details,
    )


def run_no_fuzzy_inference(input_pressure_diff, zone="AB", *, params=None, sensors=None,
                           return_details=False):
    """Replace fuzzy-state inference with the traditional one-sided CUSUM detector."""
    if zone not in ZONE_SENSORS:
        raise ValueError(f"Unknown SFLI zone: {zone}")
    if not isinstance(input_pressure_diff, pd.DataFrame):
        raise TypeError("input_pressure_diff must be a pandas DataFrame")
    if not isinstance(input_pressure_diff.index, pd.DatetimeIndex):
        raise TypeError("input_pressure_diff must have a DatetimeIndex")
    sfli_params = resolve_sfli_params(zone, params)
    sensors = ZONE_SENSORS[zone] if sensors is None else list(sensors)

    daily = input_pressure_diff.resample("D").mean()
    states = {sensor: pd.DataFrame() for sensor in sensors}
    baseline = daily.iloc[0].copy()
    cumulative = {sensor: 0.0 for sensor in sensors}
    threshold = sfli_params["leak_thresh"]

    for day, values in daily.iterrows():
        alarm = False
        for sensor in sensors:
            state = states[sensor]
            if state.empty:
                for field in ("accumulated_leak_pressure", "leak_baseline", "alarm_flag"):
                    state[field] = np.nan
            value = values[sensor]
            cumulative[sensor] = max(0, cumulative[sensor] + value - baseline[sensor])
            if value < baseline[sensor]:
                baseline[sensor] = value
            state.at[day, "accumulated_leak_pressure"] = cumulative[sensor]
            state.at[day, "leak_baseline"] = baseline[sensor]
            if cumulative[sensor] >= threshold:
                state.at[day, "alarm_flag"] = True
                alarm = True
        if alarm:
            for sensor in sensors:
                baseline[sensor] = values[sensor]
                cumulative[sensor] = 0

    leak_start_records, alarm_records = collect_leak_detection_times(states)
    detection_pressure_diff = daily.copy()
    alarm_times = list(alarm_records["alarm_time"]) if not alarm_records.empty else []
    if alarm_times:
        alarm_pressure_diff = detection_pressure_diff.loc[alarm_times, sensors].astype(float)
    else:
        alarm_pressure_diff = pd.DataFrame(columns=sensors, dtype=float)
    details = None
    if return_details:
        details = LeakageDetectionDetails(
            daily_pressure_diff=daily,
            working_pressure_diff=daily.copy(),
            baseline_offset=pd.DataFrame(0.0, index=daily.index, columns=sensors),
            sensor_detection_records=states,
            fuzzy_inference_records={},
            fuzzy_rule_scores={},
            baseline_feedback_records=pd.DataFrame(),
        )
    return LeakageDetectionResult(
        details=details,
        zone=zone,
        sfli_params=sfli_params,
        leak_start_records=leak_start_records,
        alarm_records=alarm_records,
        detection_pressure_diff=detection_pressure_diff,
        alarm_pressure_diff=alarm_pressure_diff,
    )


def _unrectified_alarm_pressure(input_pressure_diff, result, sensors):
    """Return daily pump-corrected pressure without event-baseline feedback subtraction."""
    daily = input_pressure_diff.resample("D").mean()
    alarm_times = list(result.alarm_records["alarm_time"]) if not result.alarm_records.empty else []
    if alarm_times:
        return daily.loc[alarm_times, sensors].astype(float)
    return pd.DataFrame(columns=sensors, dtype=float)


def detect_variant(input_pressure_diff, zone="AB", *, variant="full", params=None,
                   sensors=None, return_details=False):
    """Dispatch one experiment variant while keeping the formal algorithms intact."""
    variant = resolve_detection_variant(variant)
    if variant in {"full", "no-dhfc-correction"}:
        return detect_leakage(
            input_pressure_diff, zone=zone, params=params, sensors=sensors,
            return_details=return_details,
        )
    if variant == "no-noise-tolerance":
        return run_no_noise_tolerance(
            input_pressure_diff, zone=zone, params=params, sensors=sensors,
            return_details=return_details,
        )
    if variant == "no-fuzzy-inference":
        return run_no_fuzzy_inference(
            input_pressure_diff, zone=zone, params=params, sensors=sensors,
            return_details=return_details,
        )
    if variant == "no-baseline-rectification":
        if zone not in ZONE_SENSORS:
            raise ValueError(f"Unknown SFLI zone: {zone}")
        sensor_list = ZONE_SENSORS[zone] if sensors is None else list(sensors)
        result = detect_leakage(
            input_pressure_diff, zone=zone, params=params, sensors=sensor_list,
            return_details=return_details,
        )
        result.alarm_pressure_diff = _unrectified_alarm_pressure(
            input_pressure_diff, result, sensor_list
        )
        return result
    raise ValueError(f"Unknown leakage detection variant: {variant}")
