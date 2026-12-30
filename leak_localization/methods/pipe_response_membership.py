"""Build the pipe-response membership template from single-leak scenarios."""

import numpy as np
import pandas as pd


def build_pipe_response_membership(responses, sensors, pipes, expected, *, alpha=1.0, floor=1e-6):
    sensors, pipes = pd.Index(sensors), pd.Index(pipes)
    if not sensors.is_unique or not pipes.is_unique or not len(sensors) or not len(pipes):
        raise ValueError("Invalid template axes")
    if not np.isfinite([alpha, floor]).all() or min(alpha, floor) <= 0:
        raise ValueError("Invalid membership parameters")
    expected_list = list(expected)
    if len(expected_list) != len(set(expected_list)):
        raise ValueError("Duplicate expected scenarios")
    expected = set(expected_list)
    if {pipe for pipe, _ in expected} != set(pipes):
        raise ValueError("Incomplete pipe coverage")
    total = pd.DataFrame(0.0, index=sensors, columns=pipes)
    seen = set()
    for pipe, kind, corrected in responses:
        key = (pipe, kind)
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate scenario {key}")
        if not isinstance(corrected, pd.DataFrame):
            raise ValueError(f"Missing or invalid observations for {key}")
        frame = corrected.reindex(columns=sensors).astype(float)
        if frame.empty or not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Missing or invalid observations for {key}")
        total[pipe] += frame.mean(axis=0)
        seen.add(key)
    if seen != expected:
        raise ValueError(f"Missing scenarios: {sorted(expected - seen)}")
    powered = total.clip(lower=floor).pow(alpha)
    return powered.div(powered.sum(axis=0), axis=1)
