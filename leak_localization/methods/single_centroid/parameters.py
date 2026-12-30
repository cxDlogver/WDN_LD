"""Parameters owned by the single-centroid localization method."""

import numpy as np


DEFAULT_SINGLE_CENTROID_PARAMS = {
    "n_s": 1,
    "k": 10,
    "tau_s": 0.995,
    "eps": 1e-8,
    "eta_c": 0.05,
    "delta_d": 300.0,
}


def resolve_single_centroid_params(overrides=None):
    """Return validated single-centroid parameters with defaults applied."""
    params = dict(DEFAULT_SINGLE_CENTROID_PARAMS)
    if overrides:
        unknown = set(overrides) - set(params)
        if unknown:
            raise KeyError(f"Unknown single-centroid parameters: {sorted(unknown)}")
        params.update(overrides)
    for key in ("n_s", "k"):
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    tau_s = params["tau_s"]
    if isinstance(tau_s, bool) or not isinstance(tau_s, (int, float)) or not (0 <= tau_s <= 1):
        raise ValueError("tau_s must be between 0 and 1")
    eta_c = params["eta_c"]
    if isinstance(eta_c, bool) or not isinstance(eta_c, (int, float)) or not (0 < eta_c <= 1):
        raise ValueError("eta_c must be in (0, 1]")
    for key in ("eps", "delta_d"):
        value = params[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be a positive finite number")
    return params
