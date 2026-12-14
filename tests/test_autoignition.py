import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/01_autoignition_0d"
sys.path.insert(0, str(EXAMPLE))
from case import asinh_mask, sample


class AutoignitionTests(unittest.TestCase):
    def test_asinh_selection(self):
        names = ["H2", "O", "OH"]
        cfg = {"strategy": "Mixed", "asinh_species": ["OH", "H2"]}
        self.assertEqual(asinh_mask(cfg, names), [False, True, False, True])
        self.assertEqual(asinh_mask(dict(cfg, asinh_species=[]), names), [False]*4)
        for strategy in ("AllAsinh", "AllLinear"):
            self.assertEqual(asinh_mask(dict(cfg, strategy=strategy), names), [strategy == "AllAsinh"]*4)
        with self.assertRaisesRegex(ValueError, "oh"):
            asinh_mask(dict(cfg, asinh_species=["oh"]), names)

    def test_sampling(self):
        t = np.linspace(0, 1, 99)
        T = np.exp(t)
        for n in (2, 15, 40, 99):
            idx = sample(t, T, n)
            self.assertEqual(len(set(idx)), n)
            self.assertTrue(set(np.argsort(abs(np.gradient(T, t)))[-(n//2):]) <= set(idx))

    def test_lean_case(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cfg = json.loads((EXAMPLE / "config.json").read_text())
            cfg.update(equivalence_ratio=0.9, output_intervals=500)
            config_file = out / "config.json"
            config_file.write_text(json.dumps(cfg))
            for script, options in [("run_cantera.py", []), ("train_pinn.py", ["--quick"]), ("evaluate.py", [])]:
                subprocess.run([sys.executable, str(EXAMPLE / script), "--config", str(config_file),
                                "--out", str(out), *options], check=True, cwd=out,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            with np.load(out / "prediction.npz") as pred, np.load(out / "reference.npz") as ref:
                self.assertEqual(pred["fields"].shape, (501, 10))
                self.assertTrue(np.isfinite(pred["fields"]).all())
                np.testing.assert_allclose(pred["fields"][:, 1:].sum(axis=1), 1.)
                self.assertTrue((pred["fields"][:, 1:] >= 0).all())
                self.assertNotEqual(float(pred["Ea"]), cfg["Ea_initial_J_per_kmol"])
                err = np.linalg.norm(ref["fields"][:, 0]-pred["fields"][:, 0])/np.linalg.norm(ref["fields"][:, 0])
                metrics = json.loads((out / "metrics.json").read_text())
                self.assertAlmostEqual(metrics["relative_l2_percent"]["T"], 100*err)
            self.assertEqual(json.loads((out / "run.json").read_text())["steps"], 3)
