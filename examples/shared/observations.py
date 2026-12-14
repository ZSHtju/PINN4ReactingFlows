"""Sparse profiles. Each field may have its own measurement locations."""
import csv
import warnings
from pathlib import Path

import numpy as np
from .sampling import sample


def profiles(kind, ref, species):
    fields = {"T": ref["T"]}
    if kind == "counterflow":
        fields = {"u": ref["u"], "V": ref["V"], **fields}
    fractions = ref["X"] if kind == "burner" else ref["Y"]
    fields.update(dict(zip(species, fractions.T)))
    return fields


def read_measurements(directory, species, width):
    """Read one physical condition. Keep native grids, skipping missing measurements."""
    records = {}
    conditions = set()
    for filename, column in [
        ("temperature.csv", "temperature_K"),
        ("species.csv", "mole_fraction"),
    ]:
        with (Path(directory) / filename).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if not row[column].strip() or row.get("missing", "").lower() == "true":
                    continue
                if row.get("case_id"):
                    conditions.add(row["case_id"])
                name = "T" if column == "temperature_K" else row["species"]
                if name != "T" and name not in species:
                    raise ValueError(f"Unknown species: {name}")
                x, value = float(row["hab_mm"]) * 1e-3, float(row[column])
                if not (0 <= x <= width and np.isfinite(value)):
                    raise ValueError(f"Invalid measurement for {name} at {x} m")
                if (name == "T" and value <= 0) or (name != "T" and abs(value) > 1):
                    raise ValueError(f"Invalid temperature or mole fraction: {value}")
                if value < 0:
                    warnings.warn(f"Retaining signed measurement {name}={value} at {x} m")
                records.setdefault(name, []).append((x, value))
    if len(conditions) > 1:
        raise ValueError("Use one burner condition per directory")
    return {name: np.array(rows).T for name, rows in records.items()}


def observations(kind, cfg, ref, species):
    fields = profiles(kind, ref, species)
    names = list(fields)
    if kind == "burner":
        names = ["T", *cfg["observed_species"]]
        if len(set(names)) != len(names) or not set(names) <= set(fields):
            raise ValueError("Check observed_species against the mechanism")
        if cfg["measurement_directory"]:
            if cfg["noise_fraction"] != 0:
                raise ValueError("Use noise_fraction = 0 with experimental data")
            data = read_measurements(cfg["measurement_directory"], species, ref["x"][-1])
            missing = set(names) - data.keys()
            if missing:
                raise ValueError(f"Missing measured profiles: {sorted(missing)}")
            return {name: data[name] for name in names}

    idx = sample(ref["x"], ref["T"], cfg["observations"])
    rng = np.random.default_rng(cfg["seed"])
    if cfg["noise_fraction"] < 0:
        raise ValueError("noise_fraction must be nonnegative")
    data = {}
    for name in names:
        clean = fields[name][idx]
        values = clean * (1 + cfg["noise_fraction"] * rng.standard_normal(len(idx)))
        data[name] = np.stack([ref["x"][idx], values])
    return data


def save_observations(path, data):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["field", "x_m", "value"])
        for name, (x, values) in data.items():
            writer.writerows((name, a, b) for a, b in zip(x, values))
