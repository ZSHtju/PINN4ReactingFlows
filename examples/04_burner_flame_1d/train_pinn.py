"""Burner-stabilized flame: PINN training."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.flame_training import FlamePINN, train
from shared.flame_physics import burner_inlet
import torch


class BurnerFlame(FlamePINN):
    """Reconstruct fields at fixed feed conditions using partial mole-fraction data."""

    kind = "burner"

    def flow(self):
        return {"mass_flux": float(self.ref["mass_flux"])}

    def boundary_losses(self):
        x = torch.zeros(1, 1, requires_grad=True)
        state = self(x)
        feed_Y = torch.as_tensor(self.ref["feed_Y"])
        mass_flux = self.flow()["mass_flux"]
        flux_error = burner_inlet(x, state, self.chemistry, feed_Y, mass_flux)
        scaled = flux_error * self.state_scale[1:] / mass_flux
        # The argon constraint follows from the other fluxes and sum(Y) = 1.
        reactive = [i for i, name in enumerate(self.species) if name != "AR"]
        dT = state["T"] - self.cfg["flame"]["temperature_K"]
        return {
            "inlet_flux": scaled[:, reactive].square().mean(),
            "inlet_T": (dT * self.state_scale[0]).square().mean(),
            **self.outlet_losses(),
        }


if __name__ == "__main__":
    train(HERE, BurnerFlame)
