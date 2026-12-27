"""Apply SFLI baseline feedback to working pressure and offsets."""

import pandas as pd


def apply_baseline_feedback(working_pressure_diff, baseline_offset, sensors,
                            feedback_time, feedback_type):
    """Update working pressure and cumulative offsets in place.

    Returns the per-sensor correction applied at ``feedback_time``.
    """
    if feedback_type not in {"Leak", "End", "Neg"}:
        raise ValueError(f"Unsupported feedback type: {feedback_type}")
    sensors = list(sensors)
    if feedback_type in {"Leak", "End"}:
        offsets = working_pressure_diff.loc[feedback_time, sensors].astype(float)
    else:
        minimum = working_pressure_diff.loc[feedback_time, sensors].min()
        offsets = pd.Series(
            float(minimum) if minimum < 0 else 0.0,
            index=pd.Index(sensors),
            dtype=float,
        )
    working_pressure_diff.loc[:, sensors] = working_pressure_diff.loc[:, sensors].sub(offsets, axis=1)
    baseline_offset.loc[feedback_time:, sensors] = (
        baseline_offset.loc[feedback_time:, sensors].add(offsets, axis=1)
    )
    return offsets.rename("baseline_feedback_value")
