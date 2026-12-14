"""Sampling and field selection for temperature followed by species."""
import numpy as np


def asinh_mask(cfg, species_names):
    strategy = cfg["strategy"]
    if strategy in ("AllLinear", "AllAsinh"):
        return [strategy == "AllAsinh"] * (1 + len(species_names))
    if strategy != "Mixed":
        raise ValueError(f"Unknown mapping strategy: {strategy}")
    selected = cfg.get("asinh_species")
    if not isinstance(selected, list) or not all(isinstance(s, str) for s in selected):
        raise ValueError("Mixed requires asinh_species to be a list of species names")
    unknown = set(selected).difference(species_names)
    if unknown:
        raise ValueError(f"Unknown asinh_species: {sorted(unknown)}. Available: {species_names}")
    return [False, *(s in selected for s in species_names)]


def sample(t, temperature, n):
    if not 2 <= n <= len(t):
        raise ValueError("observations must be between 2 and the reference grid size")
    critical = np.argsort(abs(np.gradient(temperature, t)))[-(n // 2) :]
    rest = np.setdiff1d(np.arange(len(t)), critical)
    return np.sort(
        np.r_[critical, rest[np.linspace(0, len(rest) - 1, n - len(critical), dtype=int)]]
    )
