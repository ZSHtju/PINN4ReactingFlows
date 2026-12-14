"""Numerical checks and short end-to-end CPU runs for each steady flame."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
os.environ["DDE_BACKEND"] = "pytorch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from shared.observations import observations


class FlameTests(unittest.TestCase):
    def test_burner_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "temperature.csv").write_text("hab_mm,temperature_K\n0,333\n")
            (path / "species.csv").write_text(
                "hab_mm,species,mole_fraction\n0.1,OH,0.001\n0.2,H,0.01\n0.3,OH,\n"
            )
            cfg = {"observed_species": ["OH"], "measurement_directory": folder, "noise_fraction": 0}
            ref = {"x": np.array([0.0, 0.005]), "T": np.ones(2), "X": np.ones((2, 2))}
            data = observations("burner", cfg, ref, ["OH", "H"])
            self.assertEqual(set(data), {"T", "OH"})
            np.testing.assert_allclose(data["OH"], [[1e-4], [1e-3]])

    def test_smoke(self):
        for name, key in [
            ("02_counterflow_1d", "Lambda"),
            ("03_free_flame_1d", "sL"),
            ("04_burner_flame_1d", None),
        ]:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                for script in ("run_cantera", "train_pinn", "evaluate"):
                    command = [
                        sys.executable,
                        str(EXAMPLES / name / (script + ".py")),
                        "--out",
                        folder,
                    ]
                    if script == "train_pinn":
                        command.append("--quick")
                    subprocess.run(command, cwd=out, check=True)
                metrics = json.loads((out / "metrics.json").read_text())
                run = json.loads((out / "run.json").read_text())
                self.assertTrue((out / "profiles.png").stat().st_size > 0)
                self.assertTrue(
                    any(v != 1 for k, v in run["loss_weights"].items() if k.startswith("eq_"))
                )
                with np.load(out / "prediction.npz") as pred:
                    self.assertTrue((pred["Y"] >= 0).all())
                    np.testing.assert_allclose(pred["Y"].sum(axis=1), 1.0)
                    if key:
                        self.assertEqual(float(pred[key]), metrics[key]["inferred"])
                        self.assertNotEqual(float(pred[key]), -10000 if key == "Lambda" else 0.6)
                    else:
                        np.testing.assert_allclose(pred["X"].sum(axis=1), 1.0)
                        with (out / "observations.csv").open() as f:
                            fields = {row["field"] for row in csv.DictReader(f)}
                        self.assertEqual(fields, {"T", "H2", "O2", "H2O", "OH"})
