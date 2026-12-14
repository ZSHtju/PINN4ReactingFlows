"""Generate the burner flame reference with Cantera."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cantera as ct

from shared.flame_case import generate


def solve(gas, settings):
    mass_flux = gas.density * settings["inlet_velocity_m_s"]
    flame = ct.BurnerFlame(gas, width=settings["width_m"])
    flame.burner.T = settings["temperature_K"]
    flame.burner.X = settings["feed_X"]
    flame.burner.mdot = mass_flux
    flame.flame.set_bounds(T=(200.0, 3000.0))
    flame.set_refine_criteria(ratio=3, slope=0.05, curve=0.05)
    flame.flame.set_steady_tolerances(default=(1e-8, 1e-12))
    flame.transport_model = "mixture-averaged"
    flame.soret_enabled = False
    flame.radiation_enabled = False
    flame.energy_enabled = True
    flame.solve(loglevel=0, auto=True)
    flame.solve(loglevel=0, auto=False, refine_grid=True)
    return flame


if __name__ == "__main__":
    generate(HERE, "burner", solve)
