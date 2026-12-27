"""Default parameters owned by the localization stage."""

DEFAULT_LOCALIZATION_PARAMS = {
    "max_leak": 5,
    "lasso_threshold": 0.2,
    "lasso_lambda": 0.01,
}


def resolve_localization_params(overrides=None):
    """Return an independent localization parameter dictionary."""
    params = dict(DEFAULT_LOCALIZATION_PARAMS)
    if overrides:
        unknown = set(overrides) - set(params)
        if unknown:
            raise KeyError(f"Unknown localization parameters: {sorted(unknown)}")
        params.update(overrides)
    for key in ("max_leak", "lasso_threshold", "lasso_lambda"):
        value = params[key]
        if key == "max_leak":
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("max_leak must be a positive integer")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{key} must be a non-negative number")
    return params
