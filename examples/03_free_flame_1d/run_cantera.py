"""Generate the free flame reference with Cantera."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cantera as ct
import numpy as np
from shared.flame_case import generate


def solve(gas, settings):
    flame = ct.FreeFlame(gas, grid=np.linspace(0, settings["width_m"], 501))
    flame.set_initial_guess()
    flame.set_refine_criteria(ratio=3, slope=0.06, curve=0.12)
    flame.transport_model = "mixture-averaged"
    flame.soret_enabled = False
    flame.radiation_enabled = False
    flame.energy_enabled = True
    flame.solve(loglevel=0, auto=True)
    return flame


if __name__ == "__main__":
    generate(HERE, "free", solve)
