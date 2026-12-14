"""Two-stage 1D training with a DeepXDE network and explicit PyTorch losses."""
import csv
import json
import os
from types import SimpleNamespace

os.environ["DDE_BACKEND"] = "pytorch"
import deepxde as dde
import numpy as np
import torch
from torch import nn

from .flame_case import arguments, mixture, provenance, reference
from .flame_physics import balances, derivative, mole_fractions
from .gasmodel import GasModel, R
from .network import ModifiedMLP
from .observations import observations, profiles, save_observations
from .sampling import asinh_mask


class FlamePINN(nn.Module):
    """Subclasses specify the flow closure, unknown parameter and boundary conditions."""

    parameter_name = None

    def __init__(self, cfg, gas, ref):
        super().__init__()
        self.cfg = cfg
        self.ref = ref
        self.width = cfg["flame"]["width_m"]
        self.chemistry = GasModel(gas, SimpleNamespace(infer_parameters={}))
        self.species = gas.species_names
        self.fields = profiles(self.kind, ref, self.species)
        self.names = list(self.fields)
        self.n_flow = 2 if self.kind == "counterflow" else 0

        # T and the flow variables use the same units for labels and equations.
        # Burner measurements use X, whereas the balances always use Y.
        maxima = np.array([np.max(np.abs(v)) for v in self.fields.values()])
        self.obs_scale = torch.as_tensor(5 / np.maximum(maxima, 1e-12))
        self.state_scale = self.obs_scale.clone()
        self.state_scale[-gas.n_species :] = torch.as_tensor(
            5 / np.maximum(ref["Y"].max(axis=0), 1e-12)
        )
        self.eq_scale = self.state_scale * (self.width / 4)
        self.eq_scale[self.n_flow] /= 1000  # Reference heat capacity in J/(kg K).
        if self.n_flow:
            self.eq_scale[1:] *= self.state_scale[0]

        mask = asinh_mask(cfg, self.species)
        self.use_asinh = torch.tensor([mask[0]] * self.n_flow + mask)
        self.epsilon = cfg["epsilon"]
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.net = ModifiedMLP(
            [1] + [64] * 5 + [len(self.names)], weight_fact={"mean": 0.5, "std": 0.1}
        )
        self.low, self.high = (
            (200.0, 3000.0)
            if self.kind == "burner"
            else (cfg["flame"]["temperature_K"], float(ref["T"].max()))
        )

    def forward(self, x):
        raw = self.net(4 * x / self.width - 2)
        k = self.n_flow
        T = self.low + (self.high - self.low) * raw[:, k : k + 1].sigmoid()
        positive = nn.functional.softplus(raw[:, k + 1 :])
        Y = positive / positive.sum(dim=1, keepdim=True)
        state = {"T": T, "Y": Y}
        if self.n_flow:
            state["u"] = raw[:, :1] / self.state_scale[0]
            state["V"] = raw[:, 1:2] / self.state_scale[1]
        return state

    def observable_fields(self, state):
        fractions = state["Y"]
        if self.kind == "burner":
            fractions = mole_fractions(fractions, self.chemistry.Ws)
        flow = [state["u"], state["V"]] if self.n_flow else []
        return torch.cat([*flow, state["T"], fractions], dim=1)

    def map_residual(self, scaled, columns=slice(None)):
        return torch.where(self.use_asinh[columns], torch.asinh(scaled / self.epsilon), scaled)

    def observation_losses(self, batch):
        x, rows, columns, targets, groups = batch
        prediction = self.observable_fields(self(x))[rows, columns]
        residual = prediction - targets
        scaled = residual * self.obs_scale[columns]
        mapped = self.map_residual(scaled, columns)
        return {
            "obs_" + name: component.square().mean()
            for name, component in zip(groups, mapped.split(list(groups.values())))
        }

    def equation_losses(self, x):
        state = self(x)
        residual = balances(x, state, self.chemistry, **self.flow())
        scaled = residual * self.eq_scale
        mapped = self.map_residual(scaled)
        return dict(zip(["eq_" + name for name in self.names], mapped.square().mean(dim=0)))

    def outlet_losses(self):
        x = torch.tensor([[self.width]], requires_grad=True)
        state = self(x)
        gradients = derivative(torch.cat([state["T"], state["Y"]], dim=1), x)
        scaled = gradients * self.width * self.state_scale
        return {"outlet_T": scaled[:, 0].square().mean(), "outlet_Y": scaled[:, 1:].square().mean()}


def make_batch(data, names):
    """Evaluate the network once per unique coordinate, even for irregular measurements."""
    positions = np.concatenate([x for x, _ in data.values()])
    x, rows = np.unique(positions, return_inverse=True)
    groups = {name: len(values) for name, (_, values) in data.items()}
    columns = np.repeat([names.index(name) for name in groups], list(groups.values()))
    targets = np.concatenate([values for _, values in data.values()])
    return (
        torch.as_tensor(x[:, None]),
        torch.as_tensor(rows),
        torch.as_tensor(columns),
        torch.as_tensor(targets),
        groups,
    )


def balance_weights(model, losses, weights, smoothing):
    """Use unweighted gradient norms at the last shared hidden layer."""
    shared = list(model.net.linears[-2].parameters())
    norms = []
    for loss in losses.values():
        grads = torch.autograd.grad(loss, shared, retain_graph=True)
        norms.append(torch.cat([g.reshape(-1) for g in grads]).norm().item() + 1e-12)
    target = np.clip(np.mean(norms) / np.array(norms), 1e-3, 1e4)
    for name, value in zip(losses, target):
        weights[name] = smoothing * weights[name] + (1 - smoothing) * float(value)


def train_stage(model, batch, physics, log):
    cfg = model.cfg
    stage = "physics" if physics else "pretrain"
    steps = cfg[stage + "_steps"]
    parameters = model.parameters() if physics else model.net.parameters()
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    weights = {}
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = model.observation_losses(batch)
        if physics:
            if (step - 1) % 10 == 0:
                points = torch.rand(cfg["collocation_points"], 1) * model.width
            x = points.detach().requires_grad_(True)
            losses.update(model.equation_losses(x))
            losses.update(model.boundary_losses())
            if step == 1:
                weights = {k: 1.0 if k.startswith("eq_") else 100.0 for k in losses}
            if cfg["adaptive_weights"] and step % cfg["weight_update_period"] == 0:
                balance_weights(model, losses, weights, cfg["weight_smoothing"])
            total = sum(weights[name] * loss for name, loss in losses.items())
        else:
            total = torch.stack(list(losses.values())).mean()

        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite {stage} loss at step {step}")
        total.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 1000 == 0 or step == steps:
            value = model.parameter_value().item() if model.parameter_name else ""
            log.writerow([stage, step, total.item(), value])
            print(f"{stage} {step}/{steps}: loss={total.item():.5g}", flush=True)
    return weights


def train(here, model_type):
    out, cfg = arguments(here, training=True)
    for key in ("pretrain_steps", "physics_steps", "collocation_points", "weight_update_period"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= cfg["weight_smoothing"] < 1:
        raise ValueError("weight_smoothing must be in [0, 1)")
    dde.config.set_random_seed(cfg["seed"])
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
    kind = model_type.kind
    ref = reference(out, kind, cfg)
    gas = mixture(kind, cfg["flame"])
    model = model_type(cfg, gas, ref)
    data = observations(kind, cfg, ref, model.species)
    save_observations(out / "observations.csv", data)
    warm = data
    if kind == "burner":
        # Full synthetic profiles initialize the network, never experimental holdouts.
        warm = {name: (ref["x"], values) for name, values in model.fields.items()}

    with (out / "history.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["stage", "step", "loss_before_update", "parameter_after_update"])
        train_stage(model, make_batch(warm, model.names), False, log)
        weights = train_stage(model, make_batch(data, model.names), True, log)

    with torch.no_grad():
        state = model(torch.as_tensor(ref["x"][:, None]))
        prediction = {
            k: v.cpu().numpy().squeeze(-1) if v.shape[1] == 1 else v.cpu().numpy()
            for k, v in state.items()
        }
        if model.parameter_name:
            prediction[model.parameter_name] = model.parameter_value().item()
        if not model.n_flow:
            Y = state["Y"]
            prediction["X"] = mole_fractions(Y, model.chemistry.Ws).cpu().numpy()
            mean_weight = 1 / (Y / model.chemistry.Ws).sum(dim=1)
            rho = gas.P * mean_weight / (R * state["T"][:, 0])
            prediction["u"] = (model.flow()["mass_flux"] / rho).cpu().numpy()
    if not all(np.isfinite(v).all() for v in prediction.values()):
        raise FloatingPointError("Non-finite prediction")
    info = {
        "config": cfg,
        "reference": provenance(kind, cfg),
        "fields": model.names,
        "loss_weights": weights,
        "device": str(model.state_scale.device),
        "torch": str(torch.__version__),
        "deepxde": dde.__version__,
    }
    torch.save({"state_dict": model.state_dict(), **info}, out / "final.pt")
    np.savez(out / "prediction.npz", x=ref["x"], **prediction)
    (out / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False))
