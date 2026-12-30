"""Resolve datasets, stage-owned artifacts and cross-stage results."""

import os
import pickle
import re
from pathlib import Path
from tempfile import TemporaryDirectory


REPOSITORY = Path(__file__).resolve().parent
DETECTION = "leak_detection"
LOCALIZATION = "leak_localization"
LEGACY_RESULTS = "experimental_results"
PREPROCESSING = Path("datasets/data_preprocessing")
DETECTION_RESULTS = Path(DETECTION) / "results"
LOCALIZATION_RESULTS = Path(LOCALIZATION) / "results"
LEGACY_DETECTION_RESULTS = Path(LEGACY_RESULTS) / DETECTION
LEGACY_LOCALIZATION_RESULTS = Path(LEGACY_RESULTS) / LOCALIZATION
DETECTION_CACHE = Path(DETECTION) / "cache"
LOCALIZATION_CACHE = Path(LOCALIZATION) / "cache"
STAGES = {DETECTION, LOCALIZATION}
SINGLE_CENTROID_LOCATIONS_STEM = "single_centroid_locations"


def _root(name, default):
    return (REPOSITORY / Path(os.environ.get(name, default)).expanduser()).resolve()


DATA_ROOT = _root("WDN_DATA_ROOT", REPOSITORY / "datasets")
RUN_ROOT = _root("WDN_RUN_ROOT", REPOSITORY)
RUN_ID = os.environ.get("WDN_RUN_ID", "local")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", RUN_ID):
    raise ValueError("WDN_RUN_ID must be a single directory name.")

HISTORICAL_DIRECTORIES = (
    REPOSITORY / "datasets" / "history",
    *(REPOSITORY / stage / "history" for stage in STAGES),
    REPOSITORY / PREPROCESSING / "historical",
    REPOSITORY / LEGACY_RESULTS / "historical",
    REPOSITORY / DETECTION_RESULTS / "historical",
    *(REPOSITORY / stage / kind / "historical"
      for stage in STAGES for kind in ("analysis_inputs", "analysis_outputs")),
)
if any(RUN_ROOT.is_relative_to(root) for root in (DATA_ROOT, *HISTORICAL_DIRECTORIES)):
    raise ValueError("WDN_RUN_ROOT must be outside historical results and dataset inputs.")

LTOWN = DATA_ROOT / "l_town"
NETWORKS = LTOWN / "network_models"
OBSERVATIONS = LTOWN / "benchmark_observations"
SIMULATED = LTOWN / "simulated_scenarios"
CONFIG_ROOT = REPOSITORY / "datasets" / "l_town" / "scenario_generation" / "configuration"
SARLL_CONFIG = REPOSITORY / LOCALIZATION / "methods" / "configuration" / "sarll_daily.yalm"

# Legacy groups are read only when a cache has not yet been migrated.
DETECTION_CACHES = {
    "leak_demands.csv": "evaluation_inputs",
    "MultipleLeak.pickle": "scenario_cache",
}
LOCALIZATION_CACHES = {
    "multiple_leak_demands.pickle", "multiple_leak_pressures.pickle",
    "pipe_leak_demands.pickle", "pipe_leak_pressures.pickle",
}
LOCALIZATION_ARTIFACTS = {
    "pipe_response_membership.pickle", "Sensitivity_Matrix.pickle", "sensor_max.pickle",
    "pipe_clusters.csv", "cluster_sensitivity_vectors.csv",
}
GROUND_TRUTH = {"2018_leak_demand.csv", "2019_leak_demand.csv"}
MASKING_SCENARIO = "strong_weak_leak_masking"
_LEGACY_MASKING_SCENARIO = "pressure_reset"
PRESSURE_NETWORKS = ("ideal", "real")
PRESSURE_PERIODS = ("2018", "2019", "2018_2019")
PRESSURE_STATUSES = ("raw", "corrected")


LEAKAGE_DETECTION_VARIANTS = (
    "full",
    "no-dhfc-correction",
    "no-baseline-rectification",
    "no-fuzzy-inference",
    "no-noise-tolerance",
)
LEGACY_LEAKAGE_DETECTION_VARIANTS = {
    "no-correction": "no-dhfc-correction",
    "no-removal": "no-baseline-rectification",
    "no-fis": "no-fuzzy-inference",
    "no-state": "no-noise-tolerance",
}
_LEGACY_VARIANT_BY_CANONICAL = {
    canonical: legacy for legacy, canonical in LEGACY_LEAKAGE_DETECTION_VARIANTS.items()
}
_ALL_LEAKAGE_DETECTION_VARIANTS = (
    *LEAKAGE_DETECTION_VARIANTS,
    *LEGACY_LEAKAGE_DETECTION_VARIANTS,
)
LEAKAGE_DETECTION_ZONES = ("AB", "C")


def resolve_detection_variant(variant):
    """Map a legacy detection variant name to its canonical purpose-based name."""
    canonical = LEGACY_LEAKAGE_DETECTION_VARIANTS.get(variant, variant)
    if canonical not in LEAKAGE_DETECTION_VARIANTS:
        raise ValueError(f"Unknown leakage detection variant: {variant}")
    return canonical


def pressure_filename(network, year=None, status="raw"):
    """Name a pressure difference by network, time span and correction status."""
    if network not in PRESSURE_NETWORKS:
        raise ValueError(f"Unknown pressure network: {network}")
    if status not in PRESSURE_STATUSES:
        raise ValueError(f"Unknown pressure status: {status}")
    period = "2018_2019" if year is None else str(year)
    if period not in PRESSURE_PERIODS:
        raise ValueError(f"Unsupported pressure period: {period}")
    return f"pressure_diff_{network}_{period}_{status}.pickle"


def _raw_leakage_detection_filename(network, period, variant, zone):
    if network not in PRESSURE_NETWORKS:
        raise ValueError(f"Unknown pressure network: {network}")
    if period not in PRESSURE_PERIODS:
        raise ValueError(f"Unsupported pressure period: {period}")
    if variant not in _ALL_LEAKAGE_DETECTION_VARIANTS:
        raise ValueError(f"Unknown leakage detection variant: {variant}")
    if zone not in LEAKAGE_DETECTION_ZONES:
        raise ValueError(f"Unknown leakage detection zone: {zone}")
    return f"leak_detection_{network}_{period}_{variant}_{zone}.pickle"


def leakage_detection_filename(network, period, variant, zone):
    """Name a persisted SFLI result by network, time span, canonical variant and zone."""
    canonical = resolve_detection_variant(variant)
    return _raw_leakage_detection_filename(network, period, canonical, zone)


_LEAKAGE_DETECTION_FILE = re.compile(
    rf"leak_detection_(?:{'|'.join(PRESSURE_NETWORKS)})_"
    rf"(?:{'|'.join(PRESSURE_PERIODS)})_"
    rf"(?:{'|'.join(_ALL_LEAKAGE_DETECTION_VARIANTS)})_"
    rf"(?:{'|'.join(LEAKAGE_DETECTION_ZONES)})\.pickle"
)


_ARTIFACT_ALIASES = {
    f"{_LEGACY_MASKING_SCENARIO}.pickle": f"{MASKING_SCENARIO}.pickle",
    "sensor_sort.pickle": "pipe_response_membership.pickle",
}
_LEGACY_NAMES = {new: old for old, new in _ARTIFACT_ALIASES.items()}

# Groups are used only to locate copies made before the flat layout.
DETECTION_ARTIFACTS = {
    **{
        pressure_filename(network, year, status): "pressure_features"
        for network in PRESSURE_NETWORKS
        for year in (2018, 2019, None)
        for status in PRESSURE_STATUSES
    },
    "pump_response_model_AB.pickle": "pump_response_models",
    "pump_response_model_C.pickle": "pump_response_models",
}
PREPROCESSING_INPUTS = {
    **{
        f"{stem}_{year}.pickle": "annual_simulation_cache"
        for stem in ("leak_dataset", "no_leak_dataset", "real_dataset", "real_no_dataset")
        for year in (2018, 2019)
    },
    "no_leak_dataset_2018.pickle": "hydraulic_baselines",
    "pump_calibration_AB.pickle": "pump_response_calibration",
    "pump_calibration_C.pickle": "pump_response_calibration",
    f"{MASKING_SCENARIO}.pickle": "hydraulic_validation",
}


def _dataset_input(name):
    """Fixed data and archived experiments are read-only under WDN_DATA_ROOT."""
    if str(name) in GROUND_TRUTH:
        return _isolated_path(OBSERVATIONS, "leakage_ground_truth", name)
    if name.parts and name.parts[0] == "pump_response_trials":
        return _isolated_path(DATA_ROOT, "history", DETECTION, name)
    if str(name) in {"leakage_center.pickle", "pipe_values_fix", "pipe_values_no_fix",
                     "pipe_values_fuzzy.pickle", "pipe_values_nofuzzy.pickle"}:
        return _isolated_path(DATA_ROOT, "history", LOCALIZATION, "historical_estimates", name)
    if str(name) in {"cluster_sensitivity_vectors_raw.csv", "cluster_sensitivity_vectors_cosine.csv"}:
        return _isolated_path(DATA_ROOT, "history", LOCALIZATION, "pipe_clustering", name)
    return None


def _relative(*parts):
    path = Path(*parts)
    if path.anchor or ".." in path.parts:
        raise ValueError(f"Expected a repository-relative path, got {path}.")
    return path


def _isolated_path(base, *parts):
    path = (base / _relative(*parts)).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Path escapes its input or output directory: {path}")
    return path


def _stage_directory(stage, kind):
    if stage not in STAGES:
        raise ValueError(f"Unknown experiment stage: {stage}")
    return _relative(stage, kind)


def _historical(directory):
    return REPOSITORY / directory / "historical"


def _run(directory):
    path = _isolated_path(RUN_ROOT, directory, "runs", RUN_ID)
    if any(path.is_relative_to(root.resolve()) for root in HISTORICAL_DIRECTORIES):
        raise ValueError(f"Output path resolves into historical results: {path}")
    return path


def _read(directory, filename, *alternatives, legacy_directory=None):
    # An existing run always takes precedence over a historical copy.
    directories = (directory,) if legacy_directory is None else (directory, legacy_directory)
    for resolve in (_run, _historical):
        for source in directories:
            root = resolve(source)
            for candidate in (filename, *alternatives):
                path = _isolated_path(root, candidate)
                if path.exists():
                    return path
    return _isolated_path(_historical(directory), filename)


def _write(directory, filename):
    path = _isolated_path(_run(directory), filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def historical_outputs(stage, *parts):
    return _isolated_path(_historical(_stage_directory(stage, "analysis_outputs")), *parts)


def output_directory(stage, *parts, create=True):
    path = _isolated_path(_run(_stage_directory(stage, "analysis_outputs")), *parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def figure_directory(*parts, create=True):
    """Directory for experiment figures, under this run root when one is set."""
    path = _isolated_path(RUN_ROOT, _relative("experiments", "figure", *parts))
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def figure_path(filename):
    return _isolated_path(figure_directory(), filename)


def input_directory(stage, *parts):
    """Per-run simulation cache for the daily trial prototype."""
    path = _isolated_path(RUN_ROOT, _stage_directory(stage, "cache"), *parts, RUN_ID)
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_input(stage, *parts):
    return _read(_stage_directory(stage, "analysis_outputs"), _relative(*parts))


def _prepared_artifact(filename, preprocessing_group=None):
    name = _relative(filename)
    name = Path(_ARTIFACT_ALIASES.get(str(name), name))
    if (str(name) in DETECTION_ARTIFACTS or preprocessing_group == "pressure_features"
            or _LEAKAGE_DETECTION_FILE.fullmatch(str(name))):
        if len(name.parts) != 1:
            raise ValueError("Detection artifacts require a single filename.")
        return DETECTION_RESULTS, name
    if str(name) in PREPROCESSING_INPUTS or preprocessing_group is not None:
        if len(name.parts) != 1:
            raise ValueError("Preprocessing requires a single filename.")
        return PREPROCESSING, name
    if str(name) in DETECTION_CACHES:
        return DETECTION_CACHE, name
    if str(name) in LOCALIZATION_CACHES:
        return LOCALIZATION_CACHE, name
    if str(name) in LOCALIZATION_ARTIFACTS:
        return LOCALIZATION_RESULTS, name
    raise ValueError(f"Unknown prepared file: {name}")


def _flat_path(root, directory, filename):
    return _isolated_path(_isolated_path(root, directory), filename)


def _flat_input(directory, filename, group):
    """Read new results first, falling back to pre-migration locations."""
    alias = _LEGACY_NAMES.get(filename.name)
    names = (filename,) if alias is None else (filename, Path(alias))
    roots = tuple(dict.fromkeys((RUN_ROOT, REPOSITORY)))
    if directory == DETECTION_RESULTS:
        locations = (DETECTION_RESULTS, LEGACY_DETECTION_RESULTS)
    elif directory == LOCALIZATION_RESULTS:
        locations = (LOCALIZATION_RESULTS, LEGACY_LOCALIZATION_RESULTS)
    else:
        locations = (directory,)
    if group == "pressure_features":
        locations = (*locations, PREPROCESSING)
    for root in roots:
        for location in locations:
            for name in names:
                path = _flat_path(root, location, name)
                if path.is_file():
                    return path

    if group is None:
        return _flat_path(RUN_ROOT, directory, filename)

    # Read older checkouts without creating their former input directories.
    # Legacy pump models were shared. Measurement and pressure caches were
    # stored by run ID, either under datasets or in the stage input folders.
    candidates = [p for name in names for p in (_relative(group, name), name)]
    if group in ("pump_response_models", "scenario_cache", "hydraulic_sensitivity"):
        previous = _read(Path(LEGACY_RESULTS), *candidates)
    elif directory == DETECTION_CACHE:
        previous = _read(_stage_directory(DETECTION, "analysis_inputs"), *candidates)
    else:
        legacy = (_relative(LEGACY_RESULTS) if group == "hydraulic_baselines"
                  else _stage_directory(DETECTION, "analysis_inputs"))
        previous = _read(PREPROCESSING, *candidates, legacy_directory=legacy)
    return previous if previous.is_file() else _flat_path(RUN_ROOT, directory, filename)


def prepared_input(filename, *, preprocessing_group=None):
    name = _relative(filename)
    fixed = _dataset_input(name)
    if fixed is not None:
        return fixed
    directory, artifact = _prepared_artifact(name, preprocessing_group)
    if directory == DETECTION_CACHE:
        group = DETECTION_CACHES[artifact.name]
    elif directory == PREPROCESSING:
        group = PREPROCESSING_INPUTS.get(artifact.name, preprocessing_group)
    elif directory == DETECTION_RESULTS:
        group = DETECTION_ARTIFACTS.get(artifact.name)
    elif artifact.name == "Sensitivity_Matrix.pickle":
        group = "hydraulic_sensitivity"
    else:
        group = None
    return _flat_input(directory, artifact, group)


def prepared_output(filename, *, preprocessing_group=None):
    if _dataset_input(_relative(filename)) is not None:
        raise ValueError(f"Read-only dataset input: {filename}")
    directory, artifact = _prepared_artifact(filename, preprocessing_group)
    path = _flat_path(RUN_ROOT, directory, artifact)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def localization_cache_pair(prefix):
    """Read pressure and demand from one cache root or rebuild both from scenarios."""
    pressure = prepared_input(f"{prefix}_leak_pressures.pickle")
    demand = prepared_input(f"{prefix}_leak_demands.pickle")
    if not pressure.is_file() and not demand.is_file():
        return None
    if pressure.parent != demand.parent or not (pressure.is_file() and demand.is_file()):
        raise FileNotFoundError(f"Expected a matching pair of localization caches: {pressure}, {demand}")
    return pressure, demand


def save_pickle(target, data):
    """Replace a pickle only after serialization succeeds."""
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / target.name
        with staged.open("wb") as stream:
            pickle.dump(data, stream)
        staged.replace(target)


def handoff_input(filename):
    """Read-only access to archived handoffs for historical figure reproduction."""
    return _isolated_path(
        REPOSITORY / DETECTION_RESULTS / "historical" / "detection_to_localization", filename
    )


def leakage_detection_input(network, period, variant="full", zone="AB"):
    """Read a persisted SFLI result, falling back only to its legacy variant filename."""
    canonical = resolve_detection_variant(variant)
    names = [_raw_leakage_detection_filename(network, period, canonical, zone)]
    legacy = _LEGACY_VARIANT_BY_CANONICAL.get(canonical)
    if legacy is not None:
        names.append(_raw_leakage_detection_filename(network, period, legacy, zone))
    for name in names:
        path = prepared_input(name)
        if path.is_file():
            return path
    return prepared_input(names[0])


def leakage_detection_output(network, period, variant="full", zone="AB"):
    """Write a persisted SFLI result under leak_detection/results."""
    return prepared_output(leakage_detection_filename(network, period, variant, zone))


def detection_result(filename):
    return output_input(DETECTION, "rfloma", filename)


def detection_result_output(filename):
    return _write(_stage_directory(DETECTION, "analysis_outputs"), _relative("rfloma", filename))


def localization_result(filename):
    return output_input(LOCALIZATION, "rfloma", filename)


def localization_result_output(filename):
    return _write(_stage_directory(LOCALIZATION, "analysis_outputs"), _relative("rfloma", filename))


def single_centroid_locations_filename(zone, case_token=""):
    if zone not in LEAKAGE_DETECTION_ZONES:
        raise ValueError(f"Unknown leakage detection zone: {zone}")
    token = str(case_token)
    if token and not re.fullmatch(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*", token):
        raise ValueError(f"Invalid case token: {case_token}")
    suffix = f"_{token}" if token else ""
    return f"{SINGLE_CENTROID_LOCATIONS_STEM}{suffix}_{zone}.csv"


def single_centroid_locations_input(zone, case_token="", source_dir=None, fallback_tokens=()):
    filename = single_centroid_locations_filename(zone, case_token)
    if source_dir is not None:
        base = Path(source_dir).expanduser().resolve()
        tokens = [str(case_token)]
        for token in fallback_tokens:
            token = str(token)
            if token not in tokens:
                tokens.append(token)
        for token in tokens:
            candidate = _isolated_path(base, single_centroid_locations_filename(zone, token))
            if candidate.is_file():
                return candidate
        return _isolated_path(base, filename)
    roots = tuple(dict.fromkeys((RUN_ROOT, REPOSITORY)))
    for root in roots:
        path = _flat_path(root, LOCALIZATION_RESULTS, filename)
        if path.is_file():
            return path
    return _flat_path(RUN_ROOT, LOCALIZATION_RESULTS, filename)


def single_centroid_locations_output(zone, case_token=""):
    filename = single_centroid_locations_filename(zone, case_token)
    path = _flat_path(RUN_ROOT, LOCALIZATION_RESULTS, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def simulation_run_path(scenario):
    return _isolated_path(
        RUN_ROOT, "datasets", "l_town", "simulated_scenarios", "runs", RUN_ID, scenario
    )


def simulation_input(scenario):
    """Look in this run first, then in the main and archived scenario directories."""
    name = _relative(scenario)
    candidates = (name,)
    aliases = (MASKING_SCENARIO, _LEGACY_MASKING_SCENARIO)
    if name.parts and name.parts[0] in aliases:
        candidates = tuple(Path(alias, *name.parts[1:]) for alias in aliases)
    for candidate in candidates:
        active = simulation_run_path(candidate)
        if active.exists():
            return active
    archived = DATA_ROOT / "history" / "l_town" / "simulated_scenarios"
    for directory in (SIMULATED, archived):
        for candidate in candidates:
            path = _isolated_path(directory, candidate)
            if path.exists():
                return path
    return _isolated_path(SIMULATED, candidates[0])


def simulation_output(scenario):
    active = simulation_run_path(scenario)
    active.mkdir(parents=True, exist_ok=True)
    return active


def network_path(filename):
    # Older configurations may supply an absolute model path.
    path = Path(filename)
    return path if path.is_absolute() else _isolated_path(NETWORKS, path)
