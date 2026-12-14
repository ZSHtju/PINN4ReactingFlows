"""Freely propagating premixed flame: PINN training."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.flame_training import FlamePINN, train
import numpy as np
import torch


class FreeFlame(FlamePINN):
    """Infer flame speed from thermochemical observations without velocity labels."""

    kind = "free"
    parameter_name = "sL"

    def __init__(self, cfg, gas, ref):
        super().__init__(cfg, gas, ref)
        self.speed = torch.nn.Parameter(torch.tensor(float(cfg["initial_sL_m_s"])))

    def parameter_value(self):
        return self.speed

    def flow(self):
        return {"mass_flux": float(self.ref["feed_density"]) * self.speed}

    def boundary_losses(self):
        state = self(torch.zeros(1, 1))
        inlet = torch.cat([state["T"], state["Y"]], dim=1)
        target = torch.as_tensor(np.r_[self.low, self.ref["feed_Y"]])
        residual = (inlet - target) * self.state_scale
        return {"inlet": residual.square().mean(), **self.outlet_losses()}


if __name__ == "__main__":
    train(HERE, FreeFlame)
