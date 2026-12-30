"""Tests for the validated paper-compatible MSE training backend."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from wdn_ld.leak_detection.methods.dynamic_hydraulic_feature_correction import compatible_mse


class CompatibleMseTests(unittest.TestCase):
    def test_resolve_runtime_rejects_missing_and_wrong_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "missing.dll"
            with self.assertRaises(FileNotFoundError):
                compatible_mse.resolve_ucrt_runtime(missing)
            wrong = Path(temp) / "wrong.dll"
            wrong.write_bytes(b"not the validated runtime")
            with self.assertRaises(RuntimeError):
                compatible_mse.resolve_ucrt_runtime(wrong)

    def test_default_runtime_is_validated_when_present(self):
        if not compatible_mse.DEFAULT_UCRT_PATH.is_file():
            self.skipTest("validated SDK UCRT runtime is not present")
        runtime = compatible_mse.resolve_ucrt_runtime()
        self.assertEqual(
            hashlib.sha256(runtime.read_bytes()).hexdigest(),
            compatible_mse.VALIDATED_UCRT_SHA256,
        )

    def test_context_restores_sklearn_criterion_registry(self):
        if not compatible_mse.DEFAULT_UCRT_PATH.is_file():
            self.skipTest("validated SDK UCRT runtime is not present")
        from sklearn.tree import _classes

        original = _classes.CRITERIA_REG.get("squared_error")
        with compatible_mse.compatible_mse_training():
            self.assertEqual(_classes.CRITERIA_REG["squared_error"].__name__, "CompatMSE")
        self.assertIs(_classes.CRITERIA_REG.get("squared_error"), original)

    def test_compatible_backend_trains_small_forest(self):
        if not compatible_mse.DEFAULT_UCRT_PATH.is_file():
            self.skipTest("validated SDK UCRT runtime is not present")
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 4))
        target = features[:, 0] + 0.1 * features[:, 1]
        with compatible_mse.compatible_mse_training():
            model = RandomForestRegressor(n_estimators=2, random_state=42, n_jobs=1)
            model.fit(features, target)
        self.assertTrue(np.isfinite(model.predict(features[:3])).all())


if __name__ == "__main__":
    unittest.main()
