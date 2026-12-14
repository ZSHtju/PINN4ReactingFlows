"""Counterflow diffusion flame: PINN training."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.flame_training import FlamePINN, train
import numpy as np
import torch


class Counterflow(FlamePINN):
    """Infer the pressure-gradient eigenvalue from u, V, T and mass fractions."""

    kind = "counterflow"
    parameter_name = "Lambda"

    def __init__(self, cfg, gas, ref):
        super().__init__(cfg, gas, ref)
        self.scaled_lambda = torch.nn.Parameter(torch.tensor(cfg["initial_Lambda_Pa_m2"] * 1e-5))

    def parameter_value(self):
        return self.scaled_lambda / 1e-5

    def flow(self):
        # The local mass flux rho*u is computed inside the continuity balance.
        return {"mass_flux": None, "pressure_gradient": self.parameter_value()}

    def boundary_losses(self):
        endpoints = torch.tensor([[0.0], [self.width]])
        values = self.observable_fields(self(endpoints))
        targets = torch.as_tensor(np.stack([v[[0, -1]] for v in self.fields.values()], axis=1))
        residual = (values - targets) * self.state_scale
        return {"inlets": residual.square().mean()}


if __name__ == "__main__":
    train(HERE, Counterflow)
