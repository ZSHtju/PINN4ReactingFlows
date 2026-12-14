"""Grid errors against Cantera and separate, native-grid comparisons to measurements."""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .flame_case import arguments, mixture, provenance, reference
from .observations import profiles, read_measurements


def norm_error(prediction, target):
    norm = np.linalg.norm(target)
    if norm == 0:
        return None
    return float(100 * np.linalg.norm(prediction - target) / norm)


def compare_experiment(out, cfg, gas, ref, measurements, model_type):
    # Load only the final model. No experimental data enter the Cantera calculation.
    import torch

    model = model_type(cfg, gas, ref)
    checkpoint = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    result = {}
    with torch.no_grad():
        for name, (x, target) in measurements.items():
            field_index = model.names.index(name)
            state = model(torch.as_tensor(x[:, None]))
            pinn = model.observable_fields(state)[:, field_index].cpu().numpy()
            cantera = np.interp(x, ref["x"], model.fields[name])
            result[name] = {
                "used_in_physics_training": name in ["T", *cfg["observed_species"]],
                "count": len(x),
                "pinn_relative_l2_percent": norm_error(pinn, target),
                "cantera_relative_l2_percent": norm_error(cantera, target),
                "pinn_mae": float(np.mean(np.abs(pinn - target))),
                "cantera_mae": float(np.mean(np.abs(cantera - target))),
            }
    return result


def evaluate(here, kind, model_type=None):
    out, cfg = arguments(here)
    run = json.loads((out / "run.json").read_text())
    if run["reference"] != provenance(kind, cfg):
        raise ValueError("Prediction belongs to a different reference case")
    # Use the actual training settings, including any --quick overrides.
    cfg = run["config"]
    ref = reference(out, kind, cfg)
    gas = mixture(kind, cfg["flame"])
    with np.load(out / "prediction.npz") as data:
        pred = dict(data)
    if not np.array_equal(ref["x"], pred["x"]):
        raise ValueError("Prediction grid does not match reference")
    truth = profiles(kind, ref, gas.species_names)
    estimate = profiles(kind, pred, gas.species_names)
    truth["u"], estimate["u"] = ref["u"], pred["u"]
    metrics = {
        "composition_basis": "mole" if kind == "burner" else "mass",
        "relative_l2_vs_cantera_percent": {k: norm_error(estimate[k], v) for k, v in truth.items()},
    }
    for key, unit in (("Lambda", "Pa/m^2"), ("sL", "m/s")):
        if key in pred:
            metrics[key] = {
                "unit": unit,
                "inferred": float(pred[key]),
                "reference": float(ref[key]),
                "absolute_relative_error_percent": norm_error(pred[key], ref[key]),
            }

    data = {}
    if cfg.get("measurement_directory"):
        data = read_measurements(cfg["measurement_directory"], gas.species_names, ref["x"][-1])
        metrics["experiment"] = compare_experiment(out, cfg, gas, ref, data, model_type)
    else:
        with (out / "observations.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                data.setdefault(row["field"], []).append((float(row["x_m"]), float(row["value"])))
        data = {k: np.array(v).T for k, v in data.items()}

    labels = {"T": "Temperature (K)", "u": "Velocity (m/s)", "V": "Spread rate (1/s)"}
    panels = ["T", "H2", "O2", "H2O", "OH", "H", "O", "HO2", "H2O2"]
    if kind != "burner":
        panels = ["T", "u", "V" if kind == "counterflow" else "H2O", *panels[4:], "H2"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for ax, name in zip(axes.flat, panels):
        ax.plot(ref["x"] * 1000, truth[name], color="black", label="Cantera")
        ax.plot(ref["x"] * 1000, estimate[name], "--", color="#007477", label="PINN")
        if name in data:
            x, values = data[name]
            label = "Experiment" if "experiment" in metrics else "Observed"
            ax.scatter(x * 1000, values, facecolors="none", edgecolors="#92531a", s=12, label=label)
        ax.set(
            xlabel="Distance (mm)",
            ylabel=labels.get(name, name + " " + metrics["composition_basis"] + " fraction"),
        )
    axes.flat[0].legend(fontsize=8)
    fig.savefig(out / "profiles.png", dpi=200)
    plt.close(fig)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report)
    print(report)
