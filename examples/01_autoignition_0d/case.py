"""Shared case configuration, provenance and deterministic observation selection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cantera as ct
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from shared.sampling import asinh_mask, sample

MECHANISM = HERE.parents[1] / "mechanisms" / "h2_li_19.yaml"


def arguments(training=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    if training:
        parser.add_argument("--quick", action="store_true", help="3+3 steps; not an accuracy benchmark")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_text())
    if training and args.quick:
        cfg.update(pretrain_steps=3, physics_steps=3, collocation_points=16)
    return args, cfg


def provenance(cfg):
    keys = ["temperature_K", "pressure_atm", "equivalence_ratio", "end_time_s", "output_intervals"]
    return {**{k: cfg[k] for k in keys}, "mechanism_sha256": hashlib.sha256(MECHANISM.read_bytes()).hexdigest(),
            "cantera": ct.__version__}


def mixture(cfg):
    gas = ct.Solution(str(MECHANISM))
    gas.TP = cfg["temperature_K"], cfg["pressure_atm"] * ct.one_atm
    gas.set_equivalence_ratio(cfg["equivalence_ratio"], "H2:1", "O2:1,N2:3.76")
    return gas


def trajectory(cfg):
    gas = mixture(cfg)
    reactor = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([reactor])
    sim.rtol, sim.atol = 1e-3, 1e-15
    t = np.linspace(0., cfg["end_time_s"], cfg["output_intervals"] + 1)
    states = [np.r_[reactor.T, gas.Y]]
    # Keep the research script's 50 advances per saved output interval.
    for left, right in zip(t[:-1], t[1:]):
        for j in range(1, 51):
            sim.advance(left + (right-left)*j/50)
        states.append(np.r_[reactor.T, gas.Y])
    return t, np.asarray(states)


def reference(out, cfg):
    if json.loads((out / "reference.json").read_text()) != provenance(cfg):
        raise ValueError("Reference case mismatch. Regenerate the reference in a new --out directory.")
    with np.load(out / "reference.npz") as data:
        return data["time"], data["fields"]
