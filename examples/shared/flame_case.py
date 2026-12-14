"""Configuration and reference data for the steady flame examples."""
import argparse
import hashlib
import json
from pathlib import Path

import cantera as ct
import numpy as np

MECHANISMS = Path(__file__).resolve().parents[2] / "mechanisms"


def arguments(here, training=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=here / "config.json")
    parser.add_argument("--out", type=Path, default=here / "outputs")
    if training:
        parser.add_argument("--quick", action="store_true", help="3 + 3 steps, for testing only")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if training and args.quick:
        cfg.update(pretrain_steps=3, physics_steps=3, collocation_points=16, weight_update_period=2)
    if cfg.get("measurement_directory"):
        path = args.config.resolve().parent / cfg["measurement_directory"]
        cfg["measurement_directory"] = str(path.resolve())
    args.out.mkdir(exist_ok=True, parents=True)
    return args.out, cfg


def mechanism(kind):
    filename = "h2_li_19_ar.yaml" if kind == "burner" else "h2_li_19.yaml"
    return MECHANISMS / filename


def mixture(kind, settings):
    gas = ct.Solution(str(mechanism(kind)))
    gas.TP = settings["temperature_K"], settings["pressure_atm"] * ct.one_atm
    if kind == "burner":
        gas.TPX = gas.T, gas.P, settings["feed_X"]
    elif kind == "free":
        gas.set_equivalence_ratio(settings["equivalence_ratio"], "H2:1", "O2:1,N2:3.76")
    else:
        gas.TPX = gas.T, gas.P, "O2:1,N2:3.76"
    return gas


def provenance(kind, cfg):
    return {
        "case": kind,
        "flame": cfg["flame"],
        "cantera": ct.__version__,
        "mechanism_sha256": hashlib.sha256(mechanism(kind).read_bytes()).hexdigest(),
    }


def generate(here, kind, solve):
    out, cfg = arguments(here)
    settings = cfg["flame"]
    gas = mixture(kind, settings)
    feed_density, feed_y = gas.density, gas.Y.copy()
    flame = solve(gas, settings)
    if not np.isfinite(flame.T).all() or flame.T.max() < settings["temperature_K"] + 200:
        raise ValueError("Cold or extinguished solution: check the inlet conditions and domain.")
    if not np.isclose(flame.grid[-1], settings["width_m"]):
        raise ValueError("Cantera expanded the domain. Use a larger width_m and rerun.")
    fields = dict(
        x=flame.grid,
        u=flame.velocity,
        T=flame.T,
        Y=flame.Y.T,
        X=flame.X.T,
        feed_density=feed_density,
        feed_Y=feed_y,
    )
    if kind == "counterflow":
        fields.update(V=flame.spread_rate, Lambda=flame.L[0])
    elif kind == "free":
        fields.update(sL=flame.velocity[0])
    else:
        fields.update(mass_flux=flame.burner.mdot)
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise FloatingPointError("Non-finite Cantera solution")
    np.savez(out / "reference.npz", **fields)
    (out / "reference.json").write_text(json.dumps(provenance(kind, cfg), indent=2))
    print(f"{kind}: {len(flame.grid)} grid points, peak temperature {flame.T.max():.2f} K")


def reference(out, kind, cfg):
    if json.loads((out / "reference.json").read_text()) != provenance(kind, cfg):
        raise ValueError("Case mismatch. Run run_cantera.py with the same configuration.")
    with np.load(out / "reference.npz") as data:
        return dict(data)
