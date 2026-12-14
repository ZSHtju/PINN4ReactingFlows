"""Generate the counterflow flame reference with Cantera."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cantera as ct
import numpy as np
from shared.flame_case import generate


def solve(gas, settings):
    flame = ct.CounterflowDiffusionFlame(gas, grid=np.linspace(0, settings["width_m"], 501))
    flame.fuel_inlet.T = settings["temperature_K"]
    flame.fuel_inlet.X = "H2:1"
    flame.fuel_inlet.mdot = settings["fuel_mdot_kg_m2_s"]
    flame.oxidizer_inlet.T = settings["temperature_K"]
    flame.oxidizer_inlet.X = "O2:1,N2:3.76"
    flame.oxidizer_inlet.mdot = settings["oxidizer_mdot_kg_m2_s"]
    flame.set_refine_criteria(ratio=3, slope=0.05, curve=0.1, prune=0.02)
    flame.transport_model = "mixture-averaged"
    flame.soret_enabled = False
    flame.radiation_enabled = False
    flame.energy_enabled = True
    flame.solve(loglevel=0, auto=True)
    return flame


if __name__ == "__main__":
    generate(HERE, "counterflow", solve)
