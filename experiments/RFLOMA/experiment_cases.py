from dataclasses import dataclass

from wdn_ld.paths import (
    leakage_detection_filename,
    network_path,
    pressure_filename,
    single_centroid_locations_filename,
)


@dataclass(frozen=True)
class ExperimentCase:
    network: str = "ideal"
    period: str = "2018_2019"
    prefix: str = ""
    real_network: bool = False
    single_year: bool = False
    variant: str = "full"
    legacy_prefix: str = ""

    @property
    def status(self):
        return "raw" if self.variant == "no-dhfc-correction" else "corrected"

    @property
    def pressure_file(self):
        return pressure_filename(self.network, self.period, self.status)

    @property
    def model_path(self):
        name = "Real" if self.real_network else "Model"
        return network_path(f"L-TOWN_v2_{name}.inp")

    @property
    def events(self):
        from wdn_ld.datasets.l_town.metadata import leak_2019_data, leak_data

        return leak_2019_data if self.single_year else leak_data

    @property
    def demand_file(self):
        return "2019_leak_demand.csv" if self.single_year else "leak_demands.csv"

    @property
    def score_file(self):
        return f"{self.prefix}leak_detection_ABC.pickle"

    @property
    def legacy_score_file(self):
        return f"{self.legacy_prefix}leak_detection_ABC.pickle"

    def detection_file(self, zone):
        return leakage_detection_filename(self.network, self.period, self.variant, zone)

    def location_file(self, zone):
        return f"{self.prefix}leak_location_{zone}.pickle"

    def legacy_location_file(self, zone):
        return f"{self.legacy_prefix}leak_location_{zone}.pickle"

    @property
    def case_token(self):
        return self.prefix.rstrip("_")

    @property
    def legacy_case_token(self):
        return self.legacy_prefix.rstrip("_")

    def locations_file(self, zone):
        return single_centroid_locations_filename(zone, self.case_token)

    def legacy_locations_file(self, zone):
        return single_centroid_locations_filename(zone, self.legacy_case_token)


LEGACY_CASE_ALIASES = {
    "no-correction": "no-dhfc-correction",
    "no-removal": "no-baseline-rectification",
    "no-fis": "no-fuzzy-inference",
    "no-state": "no-noise-tolerance",
}

CASES = {
    "baseline": ExperimentCase(),
    "no-dhfc-correction": ExperimentCase(
        prefix="no_dhfc_correction_",
        variant="no-dhfc-correction",
        legacy_prefix="no_cor_",
    ),
    "no-baseline-rectification": ExperimentCase(
        prefix="no_baseline_rectification_",
        variant="no-baseline-rectification",
        legacy_prefix="no_re_",
    ),
    "no-fuzzy-inference": ExperimentCase(
        prefix="no_fuzzy_inference_",
        variant="no-fuzzy-inference",
        legacy_prefix="no_fis_",
    ),
    "no-noise-tolerance": ExperimentCase(
        prefix="no_noise_tolerance_",
        variant="no-noise-tolerance",
        legacy_prefix="no_state_",
    ),
    "transfer": ExperimentCase(
        network="real",
        prefix="real_",
        real_network=True,
        legacy_prefix="real_",
    ),
    "2019": ExperimentCase(
        period="2019",
        prefix="2019_",
        real_network=True,
        single_year=True,
        legacy_prefix="2019_",
    ),
}
ZONES = ("AB", "C")


def resolve_case_name(name):
    """Map a legacy ablation name to its canonical purpose-based case key."""
    canonical = LEGACY_CASE_ALIASES.get(name, name)
    if canonical not in CASES:
        raise KeyError(f"Unknown RFLOMA case: {name}")
    return canonical
