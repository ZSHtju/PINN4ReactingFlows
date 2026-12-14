"""Two-stage inverse training with the research gas model and gated network."""
import json
import os
from types import SimpleNamespace

os.environ["DDE_BACKEND"] = "pytorch"
import deepxde as dde
import numpy as np
import torch
from torch.nn import functional as F

from case import arguments, asinh_mask, mixture, provenance, reference, sample
from shared.gasmodel import GasModel
from shared.network import ModifiedMLP


def train(out, cfg):
    dde.config.set_random_seed(cfg["seed"])
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
    gas = mixture(cfg)
    t, y = reference(out, cfg)
    indices = sample(t, y[:, 0], cfg["observations"])
    x = t[indices, None]
    target = y[indices]
    # Columns follow the mechanism order, with temperature in the first column.
    names = ["T", *gas.species_names]
    reference_maxima = y.max(axis=0)
    if not np.all(reference_maxima > 0):
        raise ValueError(
            "Zero reference maximum: check the mechanism, mixture and integration interval."
        )
    scale = torch.as_tensor(5 / reference_maxima)
    eps = cfg["epsilon"]
    if eps <= 0:
        raise ValueError("epsilon must be positive")
    use_asinh = torch.tensor(asinh_mask(cfg, gas.species_names), device=scale.device)

    def map_residual(scaled_residual, columns=slice(None)):
        """Compress selected fields and leave the other scaled residuals linear."""
        compressed = torch.asinh(scaled_residual / eps)
        return torch.where(use_asinh[columns], compressed, scaled_residual)

    def observation_residual(prediction, observation, columns=slice(None)):
        """Process all fields in pretraining or one field per DeepXDE constraint."""
        residual = prediction - observation
        scaled_residual = residual * scale[columns]
        return map_residual(scaled_residual, columns)

    # Optimize Ea / Ea_initial for the first reaction only.
    ea0 = cfg["Ea_initial_J_per_kmol"]
    params = SimpleNamespace(
        infer_parameters={"Eas": [ea0] + [None] * (gas.n_reactions - 1)},
        scales={"Eas": [1 / ea0] + [1.0] * (gas.n_reactions - 1)},
    )
    chemistry = GasModel(gas, params)
    ea = chemistry.Eas_infer[0]
    duration = t[-1]
    low, high = min(y[0, 0], y[-1, 0]), max(y[:, 0])

    def decode(_, raw):
        temperature = low + (high - low) * raw[:, :1].sigmoid()
        positive = F.softplus(raw[:, 1:])
        mass_fractions = positive / positive.sum(dim=1, keepdim=True)
        return torch.cat((temperature, mass_fractions), dim=1)

    net = ModifiedMLP(
        [1] + [64] * 5 + [len(names)],
        weight_fact={"mean": 0.5, "std": 0.1},
        input_transform=lambda pos: (pos - duration / 2) * (4 / duration),
    )
    net.apply_output_transform(decode)

    class WarmData(dde.data.DataSet):
        def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
            residuals = observation_residual(outputs, targets)
            return residuals.square().mean()

    class Observation(dde.icbc.PointSetBC):
        def error(self, X, inputs, outputs, beg, end, aux_var=None):
            k = self.component
            prediction = outputs[beg:end, k : k + 1]
            return observation_residual(prediction, self.values, k)

    def equations(time, state):
        temperature = state[:, :1]
        mass_fractions = state[:, 1:]
        rho, cp, production_rates, heat_release = chemistry.cal_ode_variables(
            temperature, mass_fractions
        )
        derivatives = [dde.grad.jacobian(state, time, i=k, j=0) for k in range(len(names))]
        dT_dt = derivatives[0]
        dY_dt = torch.cat(derivatives[1:], dim=1)

        energy_residual = rho * cp * dT_dt - heat_release
        species_residuals = rho * dY_dt - production_rates

        # The input time interval maps to [-2, 2]. Only energy uses a heat capacity scale.
        cp_reference = 1000.0  # J/(kg K)
        inverse_time_scale = duration / 4
        residuals = torch.cat((energy_residual / cp_reference, species_residuals), dim=1)
        scaled_residuals = residuals * scale * inverse_time_scale
        mapped_residuals = map_residual(scaled_residuals)

        # DeepXDE computes a separate mean squared error for each equation.
        return list(mapped_residuals.split(1, dim=1))

    # Stage 1: fit the observations with a single mean over samples and fields.
    opts = dict(lr=1e-3, decay=("step", 1000, 0.95))
    warm = dde.Model(WarmData(x, target, x, target), net)
    warm.compile("adam", **opts)
    warm.train(iterations=cfg["pretrain_steps"], display_every=1000)
    # Stage 2: jointly optimize the network and the activation energy.
    obs = [Observation(x, target[:, k : k + 1], component=k) for k in range(len(names))]
    data = dde.data.PDE(
        dde.geometry.TimeDomain(0, duration),
        equations,
        obs,
        num_domain=cfg["collocation_points"],
        train_distribution="pseudo",
    )
    model = dde.Model(data, net)
    # DeepXDE lists equation losses first, then observation losses.
    equation_weights = [1] * len(names)
    observation_weights = [100] * len(obs)
    model.compile(
        "adam",
        **opts,
        external_trainable_variables=[ea],
        loss_weights=equation_weights + observation_weights
    )
    history, _ = model.train(
        iterations=cfg["physics_steps"],
        display_every=1000,
        callbacks=[dde.callbacks.PDEPointResampler(period=10)],
    )
    predicted = model.predict(t[:, None])
    inferred = ea.item() * ea0
    if (
        not np.isfinite(predicted).all()
        or not np.isfinite(inferred)
        or not np.isfinite(history.loss_train[-1]).all()
    ):
        raise FloatingPointError("Non-finite final result")
    checkpoint = {
        "network": net.state_dict(),
        "Ea_J_per_kmol": inferred,
        "step": model.train_state.step,
        "config": cfg,
        "time_end": float(duration),
        "temperature_bounds": (float(low), float(high)),
    }
    torch.save(checkpoint, out / "final.pt")
    np.savez(out / "prediction.npz", time=t, fields=predicted, indices=indices, Ea=inferred)
    np.savetxt(
        out / "observations.csv",
        np.column_stack([indices, x, target]),
        delimiter=",",
        header="index,time_s," + ",".join(names),
        comments="",
    )
    (out / "run.json").write_text(
        json.dumps(
            {
                "config": cfg,
                "reference": provenance(cfg),
                "checkpoint": "final physics step",
                "steps": model.train_state.step,
                "device": str(scale.device),
                "torch": torch.__version__,
                "deepxde": dde.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    args, cfg = arguments(training=True)
    train(args.out, cfg)
