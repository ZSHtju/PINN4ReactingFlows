"""Compare the final physical fields and inferred activation energy to Cantera."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from case import arguments, mixture, provenance, reference


def evaluate(out, cfg):
    t, y = reference(out, cfg)
    if json.loads((out / "run.json").read_text())["reference"] != provenance(cfg):
        raise ValueError("Prediction belongs to a different reference case")
    gas = mixture(cfg)
    with np.load(out / "prediction.npz") as result:
        assert np.array_equal(t, result["time"])
        pred, idx, inferred = result["fields"], result["indices"], float(result["Ea"])
    errors = 100*np.linalg.norm(pred-y, axis=0)/np.linalg.norm(y, axis=0)
    names = ["T", *gas.species_names]
    ea_ref = gas.reaction(0).rate.activation_energy
    metrics = {"relative_l2_percent": dict(zip(names, errors.tolist())),
               "Ea_J_per_kmol": inferred, "Ea_reference_J_per_kmol": ea_ref,
               "Ea_absolute_relative_error_percent": 100*abs(inferred/ea_ref-1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for ax, name in zip(axes.flat, ["T", "H2", "H", "H2O2"]):
        j = names.index(name)
        ax.plot(t*1000, y[:, j], "k-", label="Cantera")
        ax.plot(t*1000, pred[:, j], "--", color="#007477", label="PINN")
        ax.scatter(t[idx]*1000, y[idx, j], s=9, facecolors="none", edgecolors="#92531a", label="Observed")
        ax.set(xlabel="Time (ms)", ylabel="Temperature (K)" if j == 0 else f"{name} mass fraction")
    axes.flat[0].legend()
    fig.savefig(out / "profiles.png", dpi=200)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    args, cfg = arguments()
    evaluate(args.out, cfg)
