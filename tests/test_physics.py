"""Check differentiable gas properties against Cantera and verify flux closure."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cantera as ct
import numpy as np


class PhysicsTests(unittest.TestCase):
    def test_chemistry_and_flux(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
        os.environ["DDE_BACKEND"] = "pytorch"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from shared.flame_case import mechanism
        from shared.flame_physics import diffusive_flux
        from shared.gasmodel import GasModel

        for kind in ("free", "burner"):
            gas = ct.Solution(str(mechanism(kind)))
            gas.TPX = 1660, ct.one_atm, np.arange(1, gas.n_species + 1)
            chemistry = GasModel(gas, SimpleNamespace(infer_parameters={}))
            x = torch.zeros(1, 1, requires_grad=True)
            Y = torch.as_tensor(gas.Y[None]) + x * torch.arange(gas.n_species)
            Y = Y / Y.sum(dim=1, keepdim=True)
            props = chemistry.cal_pde_variables(torch.tensor([[gas.T]]), Y)
            expected = [
                gas.mean_molecular_weight,
                gas.density,
                gas.partial_molar_cp / gas.molecular_weights,
                gas.cp_mass,
                gas.viscosity,
                gas.thermal_conductivity,
                gas.mix_diff_coeffs,
                gas.net_production_rates * gas.molecular_weights,
                gas.heat_release_rate,
            ]
            for actual, target in zip(props, expected):
                np.testing.assert_allclose(
                    actual.detach().numpy().ravel(), target, rtol=1e-9, atol=1e-10
                )
            flux = diffusive_flux(x, Y, chemistry.Ws, props[0], props[1], props[6])
            self.assertGreater(flux.abs().max().item(), 0.0)
            self.assertAlmostEqual(flux.sum().item(), 0.0, places=12)
