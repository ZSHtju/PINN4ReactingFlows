"""Steady 1D balances. Spatial derivatives include the variation of transport properties."""
import torch


def derivative(values, x):
    """Each network row depends only on its own coordinate."""
    gradients = [
        torch.autograd.grad(column.sum(), x, create_graph=True)[0]
        for column in values.split(1, dim=1)
    ]
    return torch.cat(gradients, dim=1)


def mole_fractions(Y, weights):
    moles = Y / weights
    return moles / moles.sum(dim=1, keepdim=True)


def diffusive_flux(x, Y, weights, mean_weight, rho, diffusion):
    X = mole_fractions(Y, weights)
    flux = -rho * (weights / mean_weight) * diffusion * derivative(X, x)
    # Remove the net diffusive mass flux in the mass-averaged frame.
    return flux - Y * flux.sum(dim=1, keepdim=True)


def balances(x, state, chemistry, mass_flux, pressure_gradient=None):
    """Return dimensional equation residuals in the order [u, V,] T, Y_1, ..., Y_K."""
    T, Y = state["T"], state["Y"]
    (
        W,
        rho,
        cp_species,
        cp,
        viscosity,
        conductivity,
        diffusion,
        rates,
        heat,
    ) = chemistry.cal_pde_variables(T, Y)
    flux = diffusive_flux(x, Y, chemistry.Ws, W, rho, diffusion)
    residuals = []
    if pressure_gradient is not None:
        u, V = state["u"], state["V"]
        mass_flux = rho * u
        dV_dx = derivative(V, x)
        continuity = derivative(mass_flux, x) + 2 * rho * V
        momentum = (
            mass_flux * dV_dx
            + rho * V.square()
            + pressure_gradient
            - derivative(viscosity * dV_dx, x)
        )
        residuals.extend([continuity, momentum])

    dT_dx = derivative(T, x)
    enthalpy_diffusion = (flux * cp_species).sum(dim=1, keepdim=True) * dT_dx
    energy = (
        mass_flux * cp * dT_dx - derivative(conductivity * dT_dx, x) + enthalpy_diffusion - heat
    )
    species = mass_flux * derivative(Y, x) + derivative(flux, x) - rates
    return torch.cat([*residuals, energy, species], dim=1)


def burner_inlet(x, state, chemistry, feed_Y, mass_flux):
    """Inlet mass fractions need not equal the feed composition when diffusion is present."""
    Y = state["Y"]
    W, rho, _, _, _, _, diffusion, _, _ = chemistry.cal_pde_variables(state["T"], Y)
    flux = diffusive_flux(x, Y, chemistry.Ws, W, rho, diffusion)
    return mass_flux * (Y - feed_Y) + flux
