"""Daily single-centroid localization for one or more monitoring zones."""

from collections.abc import Mapping

import pandas as pd

from .centroid import PipeResponseMatcher, compute_leakage_center_single
from .parameters import resolve_single_centroid_params


def _empty_locations():
    return pd.DataFrame({
        "time": pd.Series(dtype="datetime64[ns]"),
        "x_center": pd.Series(dtype=float),
        "y_center": pd.Series(dtype=float),
    })


def iter_alarm_matches(alarm_pressure, pipe_coords, matcher, params):
    """Yield alarm day, pipe probabilities, centroid and selected pipes."""
    if not isinstance(alarm_pressure, pd.DataFrame):
        raise TypeError("alarm_pressure must be a pandas DataFrame")
    for day, readings in alarm_pressure.iterrows():
        probabilities, _, _ = matcher.match(
            readings,
            n_s=params["n_s"],
            tau_s=params["tau_s"],
            eps=params["eps"],
        )
        center, pipes = compute_leakage_center_single(
            probabilities,
            pipe_coords,
            eta_c=params["eta_c"],
            delta_d=params["delta_d"],
        )
        yield day, probabilities, center, pipes


def localize_zone(alarm_pressure, pipe_coords, matcher, params):
    """Localize all alarm days of one zone and return time and coordinates."""
    rows = []
    for day, probabilities, center, pipes in iter_alarm_matches(
        alarm_pressure, pipe_coords, matcher, params
    ):
        if center is None:
            continue
        rows.append((day, float(center[0]), float(center[1])))
    if not rows:
        return _empty_locations()
    frame = pd.DataFrame(rows, columns=["time", "x_center", "y_center"])
    frame["time"] = pd.to_datetime(frame["time"])
    frame["x_center"] = frame["x_center"].astype(float)
    frame["y_center"] = frame["y_center"].astype(float)
    return frame


def localize_zone_details(alarm_pressure, pipe_coords, matcher, params):
    """Return pipe probabilities and detailed centroids for legacy detail files."""
    if not isinstance(alarm_pressure, pd.DataFrame):
        raise TypeError("alarm_pressure must be a pandas DataFrame")
    centroids = pd.DataFrame(
        index=alarm_pressure.index, columns=["x_center", "y_center", "pipes"]
    )
    probability_columns = {}
    dropped = []
    for day, probabilities, center, pipes in iter_alarm_matches(
        alarm_pressure, pipe_coords, matcher, params
    ):
        probability_columns[day] = probabilities
        if center is None:
            dropped.append(day)
            continue
        centroids.loc[day, "x_center"] = center[0]
        centroids.loc[day, "y_center"] = center[1]
        centroids.loc[day, "pipes"] = pipes
    if probability_columns:
        pipe_probabilities = pd.DataFrame(probability_columns).reindex(
            columns=alarm_pressure.index
        )
    else:
        pipe_probabilities = pd.DataFrame(columns=alarm_pressure.index)
    if dropped:
        centroids = centroids.drop(index=dropped)
    return pipe_probabilities, centroids


def run_single_centroid(alarm_pressure_by_zone, sensor_template, pipe_coords, *, params=None):
    """Run single-centroid localization with one shared template matcher."""
    if not isinstance(alarm_pressure_by_zone, Mapping):
        raise TypeError("alarm_pressure_by_zone must be a mapping of zone to DataFrame")
    resolved = resolve_single_centroid_params(params)
    matcher = PipeResponseMatcher(sensor_template, k=resolved["k"])
    return {
        zone: localize_zone(alarm_pressure, pipe_coords, matcher, resolved)
        for zone, alarm_pressure in alarm_pressure_by_zone.items()
    }
