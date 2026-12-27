"""Hydraulic inputs and output names for the seven RFLOMA experiments."""

from dataclasses import dataclass

from wdn_ld.datasets.l_town.metadata import leak_2019_data, leak_data
from wdn_ld.leak_detection.methods.paths import (
    leakage_detection_filename,
    network_path,
    pressure_filename,
)


@dataclass(frozen=True)
class ExperimentCase:
    network: str = "ideal"
    period: str = "2018_2019"
    prefix: str = ""
    real_network: bool = False
    single_year: bool = False
    variant: str = "full"

    @property
    def status(self):
        return "raw" if self.variant == "no-correction" else "corrected"

    @property
    def pressure_file(self):
        return pressure_filename(self.network, self.period, self.status)

    @property
    def model_path(self):
        name = "Real" if self.real_network else "Model"
        return network_path(f"L-TOWN_v2_{name}.inp")

    @property
    def events(self):
        return leak_2019_data if self.single_year else leak_data

    @property
    def demand_file(self):
        return "2019_leak_demand.csv" if self.single_year else "leak_demands.csv"

    @property
    def score_file(self):
        return f"{self.prefix}leak_detection_ABC.pickle"

    def detection_file(self, zone):
        return leakage_detection_filename(self.network, self.period, self.variant, zone)

    def location_file(self, zone):
        return f"{self.prefix}leak_location_{zone}.pickle"


CASES = {
    "baseline": ExperimentCase(),
    "no-correction": ExperimentCase(prefix="no_cor_", variant="no-correction"),
    "no-removal": ExperimentCase(prefix="no_re_", variant="no-removal"),
    "no-fis": ExperimentCase(prefix="no_fis_", variant="no-fis"),
    "no-state": ExperimentCase(prefix="no_state_", variant="no-state"),
    "transfer": ExperimentCase(network="real", prefix="real_", real_network=True),
    "2019": ExperimentCase(
        period="2019", prefix="2019_", real_network=True, single_year=True,
    ),
}
ZONES = ("AB", "C")
