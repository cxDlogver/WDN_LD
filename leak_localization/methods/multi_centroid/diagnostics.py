"""Concurrent leakage diagnostics used by multi-source localization studies."""

import numpy as np
import pandas as pd

from wdn_ld.datasets.l_town.metadata import DMA_AB_sensors, DMA_C_sensors
from wdn_ld.leak_localization.methods.multi_centroid.parameters import (
    resolve_localization_params,
)
from wdn_ld.leak_localization.methods.multi_centroid.sparse_inversion import (
    compute_leakage_centers,
    defuzzify_leak_probability_cluster,
)


class ConcurrentLeakDiagnostic:
    """Estimate multiple leak centroids from prepared daily alarm pressures."""

    def __init__(self, *, select_sensors, pipe_coords, pipe_cluster_df,
                 localization_params=None, zone=None):
        self.select_sensors = list(select_sensors)
        self.pipe_coords = pipe_coords
        self.pipe_cluster_df = pipe_cluster_df
        self.localization_params = resolve_localization_params(localization_params)
        if zone is None:
            if self.select_sensors == list(DMA_AB_sensors):
                zone = "AB"
            elif self.select_sensors == list(DMA_C_sensors):
                zone = "C"
            else:
                raise ValueError("select_sensors must match DMA_AB_sensors or DMA_C_sensors")
        self.zone = zone

    def localize(self, pressure_detection: pd.DataFrame):
        """Locate multiple centers for each time in prepared alarm pressures."""
        if not isinstance(pressure_detection, pd.DataFrame):
            raise TypeError("pressure_detection must be a pandas DataFrame")
        max_leak = self.localization_params["max_leak"]
        times = pressure_detection.index
        leak_range = list(range(1, max_leak + 1))
        self.residual_df = pd.DataFrame(index=times, columns=leak_range, dtype=float)
        self.weights_df = pd.DataFrame(
            index=self.pipe_coords.index,
            columns=pd.MultiIndex.from_product([times, leak_range]),
        )
        self.combination_df = pd.DataFrame(index=times, columns=leak_range, dtype=object)

        for t in times:
            values = pressure_detection.loc[t, :]
            for k in leak_range:
                combo, residual, weights = defuzzify_leak_probability_cluster(
                    sensor_values=values,
                    p=10,
                    sensors=self.select_sensors,
                    lambda_=self.localization_params["lasso_lambda"],
                    leak_count=k,
                )
                if isinstance(residual, (list, tuple, np.ndarray)):
                    residual_val = float(residual[0])
                else:
                    residual_val = float(residual)
                self.residual_df.at[t, k] = residual_val
                self.weights_df.loc[:, (t, k)] = (
                    weights.reindex(self.pipe_coords.index).fillna(0).astype(float)
                )
                self.combination_df.at[t, k] = combo

        threshold = self.localization_params["lasso_threshold"]
        self.best_k_series = pd.Series(index=times, dtype=int)
        self.best_weights_df = pd.DataFrame(
            index=self.pipe_coords.index, columns=times, dtype=float
        )
        self.best_combination_series = pd.Series(index=times, dtype=object)

        for t in times:
            res_row = self.residual_df.loc[t].fillna(np.inf)
            chosen_k = max_leak
            for k in range(2, max_leak + 1):
                prev, curr = res_row[k - 1], res_row[k]
                if not np.isfinite(prev) or not np.isfinite(curr):
                    continue
                rel_drop = (prev - curr) / prev if prev != 0 else 0.0
                if rel_drop < threshold:
                    chosen_k = k - 1
                    break
            self.best_k_series[t] = chosen_k
            self.best_weights_df.loc[:, t] = self.weights_df.loc[:, (t, chosen_k)]
            self.best_combination_series[t] = self.combination_df.at[t, chosen_k]

        self.leakage_centers = compute_leakage_centers(
            max_leak=max_leak,
            times=times,
            pipe_coords=self.pipe_coords,
            best_k_series=self.best_k_series,
            best_weights_df=self.best_weights_df,
            pipe_cluster_df=self.pipe_cluster_df,
        )
        return self.leakage_centers
