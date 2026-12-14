"""Differentiable thermodynamics, transport and reaction rates for the PINN."""

import deepxde as dde
import torch
import numpy as np

dtype = torch.float64
np_dtype = np.float64
dde.config.set_default_float("float64")
device = torch.get_default_device()

torch.set_default_dtype(dtype)

R = 8314.46261815324  # J/(kmol K)


class GasModel:
    def __init__(self, gas, args):
        self.args = args
        self.gas = gas
        self.species = gas.species()
        self.reactions = gas.reactions()
        self.n_species = gas.n_species
        self.n_reactions = gas.n_reactions

        # Standard and operating pressures (Pa).
        self.P_ref = torch.tensor(101325.0, dtype=dtype, device=device)
        self.P = torch.tensor(self.gas.P, dtype=dtype, device=device)

        # Species molecular weights (kg/kmol), in mechanism order.
        self.Ws = torch.tensor(self.gas.molecular_weights, dtype=dtype, device=device)
        self.Ws_recip = 1.0 / self.Ws

        # Each NASA-7 row contains T_mid, seven high-T and seven low-T coefficients.
        coeffs_15 = np.array([self.species[k].thermo.coeffs for k in range(self.n_species)])
        self.coeffs_15 = torch.tensor(coeffs_15, dtype=dtype, device=device)
        self.T_mediums = self.coeffs_15[:, 0]

        # Transport polynomials for the spatial equations only.
        coeffs_mu = np.array([self.gas.get_viscosity_polynomial(k) for k in range(self.n_species)])
        self.coeffs_mu = torch.tensor(coeffs_mu, dtype=dtype, device=device)

        coeffs_lam = np.array([self.gas.get_thermal_conductivity_polynomial(k) for k in range(self.n_species)])
        self.coeffs_lam = torch.tensor(coeffs_lam, dtype=dtype, device=device)

        # Binary diffusion fits have shape (n_species, n_species, 5).
        coeffs_Dkj = []
        for k in range(self.n_species):
            coeffs_Dkj.append([self.gas.get_binary_diff_coeffs_polynomial(k, j) for j in range(self.n_species)])
        self.coeffs_Dkj = torch.tensor(np.array(coeffs_Dkj), dtype=dtype, device=device)

        self.diag_mask = torch.eye(self.n_species, dtype=torch.bool, device=device)

        # Stoichiometric matrices have one row per species and one column per reaction.
        self.nu_reactants = torch.tensor(self.gas.reactant_stoich_coeffs, dtype=dtype, device=device)
        self.nu_products = torch.tensor(self.gas.product_stoich_coeffs, dtype=dtype, device=device)
        self.nu = self.nu_products - self.nu_reactants
        self.nu_sum = torch.sum(self.nu, dim=0)

        # Select the rate expression for each reaction.
        reaction_types = [reaction.reaction_type for reaction in self.gas.reactions()]
        self.is_Arrhenius = torch.tensor(list(map(lambda s: True if s == "Arrhenius" else False, reaction_types)), device=device)
        self.is_three_body_Arrhenius = torch.tensor(list(map(lambda s: True if s == "three-body-Arrhenius" else False, reaction_types)), device=device)
        self.is_falloff_Lindemann = torch.tensor(list(map(lambda s: True if s == "falloff-Lindemann" else False, reaction_types)), device=device)
        self.is_falloff_Troe = torch.tensor(list(map(lambda s: True if s == "falloff-Troe" else False, reaction_types)), device=device)
        self.is_falloff = self.is_falloff_Lindemann | self.is_falloff_Troe

        self.is_reversible = torch.tensor([reaction.reversible for reaction in self.gas.reactions()], device=device)

        # Explicit reaction orders override the reactant stoichiometry.
        orders = self.nu_reactants.clone()
        for k in range(self.n_reactions):
            reaction = self.gas.reaction(k)
            if reaction.orders:
                for name, order in reaction.orders.items():
                    orders[self.gas.species_index(name), k] = order
        self.reaction_orders = orders

        # Rows without a third body are masked out before evaluating efficiencies.
        efficiencies_all = []
        for i in range(self.n_reactions):
            reaction = self.gas.reaction(i)
            if reaction.third_body is not None:
                eff_dict = reaction.third_body.efficiencies
                default_eff = reaction.third_body.default_efficiency
                efficiencies = np.array([eff_dict.get(s, default_eff) for s in self.gas.species_names])
                efficiencies_all.append(efficiencies)
            else:
                efficiencies_all.append(np.ones(self.n_species) * np.nan)
        self.efficiencies_all = torch.tensor(np.array(efficiencies_all), dtype=dtype, device=device)

        # Arrhenius rows: [A, b, Ea (J/kmol)]. Falloff reactions also use a low-pressure row.
        AbEs = []
        AbE_ls = []
        Troe_coeffs = []  # [alpha, T3, T1, T2]

        for i, reaction in enumerate(self.gas.reactions()):
            rate = reaction.rate
            if reaction.rate.type == "falloff":
                AbEs.append([rate.high_rate.pre_exponential_factor, rate.high_rate.temperature_exponent, rate.high_rate.activation_energy])
                AbE_ls.append([rate.low_rate.pre_exponential_factor, rate.low_rate.temperature_exponent, rate.low_rate.activation_energy])
                coeffs = list(rate.falloff_coeffs)
                if len(coeffs) < 4:
                    coeffs += [0.0] * (4 - len(coeffs))
                Troe_coeffs.append(coeffs)
            elif reaction.rate.type == "Arrhenius":
                AbEs.append([rate.pre_exponential_factor, rate.temperature_exponent, rate.activation_energy])
                AbE_ls.append([1.0, 0.0, 0.0])
                Troe_coeffs.append([0.0, 0.0, 0.0, 0.0])

        self.AbEs = torch.tensor(AbEs, dtype=dtype, device=device)
        self.AbE_ls = torch.tensor(AbE_ls, dtype=dtype, device=device)
        self.Troe_coeffs = torch.tensor(np.array(Troe_coeffs), dtype=dtype, device=device)

        # Only the selected activation energies are trainable, in scaled units.
        self.base_Eas = self.AbEs[:, 2].clone()
        self.Eas_infer = [None] * self.n_reactions
        self.infer_indices = []
        if "Eas" in args.infer_parameters:
            for k in range(self.n_reactions):
                if args.infer_parameters["Eas"][k] is not None:
                    val = args.infer_parameters["Eas"][k] * args.scales["Eas"][k]
                    self.Eas_infer[k] = torch.nn.Parameter(torch.tensor([val], dtype=dtype, device=device))
                    self.infer_indices.append(k)

        # Precompute the molecular-weight factors in Wilke's mixing rule.
        W_ratio_sqrt = torch.sqrt(torch.outer(self.Ws, self.Ws_recip))
        self.W_ratio_qtr = W_ratio_sqrt ** (-0.5)
        self.Wilke_const = (8.0 ** (-0.5)) * ((1.0 + W_ratio_sqrt ** 2) ** (-0.5))

        # Store the Arrhenius prefactors in log space.
        self.ln_A = torch.log(self.AbEs[:, 0] + 1e-30)
        self.ln_A_ls = torch.log(self.AbE_ls[:, 0] + 1e-30)

        self.valid_T3_mask = (self.Troe_coeffs[:, 1] >= 1e-10).to(dtype)
        self.valid_T1_mask = (self.Troe_coeffs[:, 2] <= 1e10).to(dtype)
        self.is_rev_float = self.is_reversible.to(dtype)

    def cal_pde_variables(self, T, Ys):
        """Evaluate flame properties for T (N, 1) in K and mass fractions Ys (N, K).

        Return mean molecular weight, density, species and mixture heat capacities,
        viscosity, thermal conductivity, mixture-averaged diffusivities, species
        mass production rates and volumetric heat release. K is the species count.
        """
        # Ideal gas law: W in kg/kmol, rho in kg/m^3 and cs in kmol/m^3.
        sum_Yi_Wi = torch.matmul(Ys, self.Ws_recip[:, None])
        W = 1.0 / (sum_Yi_Wi + 1e-30)
        rho = self.P * W / (R * T)
        Xs = Ys * W * self.Ws_recip + 1e-30
        cs = Ys / self.Ws * rho + 1e-30

        # Choose the NASA-7 branch for each temperature and species.
        logT = torch.log(T)

        is_bigger = T > self.T_mediums
        coeffs = torch.where(is_bigger.unsqueeze(-1),
                             self.coeffs_15[:, 1:8],
                             self.coeffs_15[:, 8:15])

        # Convert molar heat capacities to mass-specific values before mixing.
        cps_mole = R * (
            coeffs[:, :, 0] + T * (
                coeffs[:, :, 1] + T * (
                    coeffs[:, :, 2] + T * (
                        coeffs[:, :, 3] + T * coeffs[:, :, 4]
                    )
                )
            )
        )
        cps = cps_mole * self.Ws_recip
        cp = torch.sum(cps * Ys, dim=-1, keepdim=True)

        # Standard molar enthalpies (J/kmol).
        hs_mole = R * T * (
            coeffs[:, :, 0] + coeffs[:, :, 5] / T + T * (
                coeffs[:, :, 1] / 2.0 + T * (
                    coeffs[:, :, 2] / 3.0 + T * (
                        coeffs[:, :, 3] / 4.0 + T * coeffs[:, :, 4] / 5.0
                    )
                )
            )
        )

        # Standard molar entropies (J/kmol/K).
        ss_mole_R = (
            coeffs[:, :, 0] * logT + coeffs[:, :, 6] + T * (
                coeffs[:, :, 1] + T * (
                    coeffs[:, :, 2] / 2.0 + T * (
                        coeffs[:, :, 3] / 3.0 + T * coeffs[:, :, 4] / 4.0
                    )
                )
            )
        )
        ss_mole = ss_mole_R * R

        # Evaluate species transport properties from polynomials in log(T).
        poly_mu = self.coeffs_mu[:, 0] + logT * (
            self.coeffs_mu[:, 1] + logT * (
                self.coeffs_mu[:, 2] + logT * (
                    self.coeffs_mu[:, 3] + logT * self.coeffs_mu[:, 4]
                )
            )
        )
        mus = (poly_mu * T**0.25)**2

        poly_lam = self.coeffs_lam[:, 0] + logT * (
            self.coeffs_lam[:, 1] + logT * (
                self.coeffs_lam[:, 2] + logT * (
                    self.coeffs_lam[:, 3] + logT * self.coeffs_lam[:, 4]
                )
            )
        )
        lams = poly_lam * T**0.5

        # Add a species-pair dimension for binary diffusivities.
        logT_3D = logT.unsqueeze(-1)
        poly_Dkj = self.coeffs_Dkj[:, :, 0] + logT_3D * (
            self.coeffs_Dkj[:, :, 1] + logT_3D * (
                self.coeffs_Dkj[:, :, 2] + logT_3D * (
                    self.coeffs_Dkj[:, :, 3] + logT_3D * self.coeffs_Dkj[:, :, 4]
                )
            )
        )
        Dkjs = poly_Dkj * (T.unsqueeze(-1) ** 1.5) / self.P

        # Wilke's mixing rule for viscosity.
        mus_recip = 1.0 / (mus + 1e-30)
        mu_ratio_sqrt = torch.sqrt(mus.unsqueeze(2) * mus_recip.unsqueeze(1))
        phi_kj = (1.0 + mu_ratio_sqrt * self.W_ratio_qtr)**2 * self.Wilke_const
        denom_mu = torch.matmul(phi_kj, Xs.unsqueeze(2)).squeeze(2)
        mu = torch.sum(Xs * mus / (denom_mu + 1e-30), dim=-1, keepdim=True)

        # Average the arithmetic and harmonic means of species conductivities.
        term1_lam = torch.sum(Xs * lams, dim=-1, keepdim=True)
        term2_lam = 1.0 / torch.sum(Xs / (lams + 1e-30), dim=-1, keepdim=True)
        lam = 0.5 * (term1_lam + term2_lam)

        # Exclude self-diffusion from the mixture-averaged diffusivities.
        Dkjs_reci = 1.0 / (Dkjs + 1e-30)
        Dkjs_reci_masked = torch.where(self.diag_mask, torch.zeros_like(Dkjs_reci), Dkjs_reci)
        denom_D = torch.matmul(Dkjs_reci_masked, Xs.unsqueeze(2)).squeeze(2)
        Dkm_apo = (1.0 - Ys) / (denom_D + 1e-30)

        # Convert equilibrium constants from pressure to concentration units.
        delta_h0 = torch.matmul(hs_mole, self.nu)
        delta_s0 = torch.matmul(ss_mole, self.nu)
        lnKp = (delta_s0 - delta_h0 / T) / R
        lnKc = lnKp + self.nu_sum * torch.log(self.P_ref / (R * T))

        # Recover dimensional activation energies without detaching their gradients.
        Eas = self.base_Eas.clone()
        if len(self.infer_indices) > 0:
            infer_vals = torch.stack([self.Eas_infer[k] / self.args.scales["Eas"][k] for k in self.infer_indices])
            Eas[self.infer_indices] = infer_vals.view(-1)

        invT = 1.0 / T

        # Forward Arrhenius rates in log space.
        ln_k_high = self.ln_A + self.AbEs[:, 1] * logT - Eas * invT / R
        ln_k_f = ln_k_high.clone()

        # Effective third-body concentrations for three-body and falloff reactions.
        c_M = torch.ones([T.shape[0], self.n_reactions], dtype=dtype, device=device)
        is_threebody_falloff = self.is_three_body_Arrhenius | self.is_falloff
        if torch.any(is_threebody_falloff):
            c_M[:, is_threebody_falloff] = torch.matmul(cs, self.efficiencies_all[is_threebody_falloff, :].T)

        ln_c_M = torch.log(c_M + 1e-30)

        if torch.any(self.is_three_body_Arrhenius):
            mask = self.is_three_body_Arrhenius
            ln_k_f[:, mask] += ln_c_M[:, mask]

        if torch.any(self.is_falloff):
            mask = self.is_falloff
            ln_k_low = self.ln_A_ls[mask] + self.AbE_ls[mask, 1] * logT - self.AbE_ls[mask, 2] * invT / R
            ln_Pr = ln_k_low + ln_c_M[:, mask] - ln_k_high[:, mask]

            # Compute log(Pr / (1 + Pr)) without exponentiating Pr.
            ln_L = ln_Pr - torch.nn.functional.softplus(ln_Pr)
            ln_k_f[:, mask] += ln_L

            # Apply Troe broadening to the corresponding falloff reactions.
            if torch.any(self.is_falloff_Troe):
                t_mask = self.is_falloff_Troe
                coeffs_troe = self.Troe_coeffs[t_mask]
                alpha, T3, T1, T2 = coeffs_troe[:, 0], coeffs_troe[:, 1], coeffs_troe[:, 2], coeffs_troe[:, 3]

                term1 = (1 - alpha) * torch.exp(-T / (T3 + 1e-30)) * self.valid_T3_mask[t_mask]
                term2 = alpha * torch.exp(-T / (T1 + 1e-30)) * self.valid_T1_mask[t_mask]
                term2 = term2 + alpha * (~self.valid_T1_mask[t_mask].bool()).to(dtype)
                Fcent = term1 + term2
                has_T2 = torch.isfinite(T2) & (torch.abs(T2) > 1e-30)
                if torch.any(has_T2):
                    term3 = torch.zeros_like(Fcent)
                    term3[:, has_T2] = torch.exp(-T2[has_T2] / T)
                    Fcent = Fcent + term3
                logFcent = torch.log10(Fcent + 1e-30)

                ln_Pr_troe = ln_Pr[:, self.is_falloff_Troe[self.is_falloff]]
                logPr = ln_Pr_troe / np.log(10.0)

                c = -0.4 - 0.67 * logFcent
                n = 0.75 - 1.27 * logFcent
                d = 0.14
                f = (logPr + c) / (n - d * (logPr + c))
                log_F_troe = logFcent / (1.0 + f * f)
                ln_F_troe = log_F_troe * np.log(10.0)
                ln_k_f[:, t_mask] += ln_F_troe

        # Compute forward and reverse rates of progress in log space.
        log_cs = torch.log(cs + 1e-30)

        ln_rop_f = ln_k_f + torch.matmul(log_cs, self.reaction_orders)
        ln_rop_f = torch.clamp(ln_rop_f, min=-100.0, max=80.0)
        rop_f = torch.exp(ln_rop_f)

        if torch.any(self.is_reversible):
            ln_rop_r_base = torch.matmul(log_cs, self.nu_products)
            ln_rop_r = ln_k_f - lnKc + ln_rop_r_base

            ln_rop_r = torch.clamp(ln_rop_r, min=-100.0, max=80.0)
            rop_r = torch.exp(ln_rop_r) * self.is_rev_float

            rop = rop_f - rop_r
        else:
            rop = rop_f

        # Convert molar production rates to kg/m^3/s.
        omega_dot_mole = torch.matmul(rop, self.nu.T)
        wdot = omega_dot_mole * self.Ws

        # Exothermic reactions contribute positive heat release (W/m^3).
        wTdot = -torch.sum(rop * delta_h0, dim=-1, keepdim=True)

        return W, rho, cps, cp, mu, lam, Dkm_apo, wdot, wTdot

    def cal_ode_variables(self, T, Ys):
        """Evaluate the source terms for a constant-pressure reactor.

        T contains temperatures in kelvin (N, 1). Ys contains mass fractions
        (N, n_species) in mechanism order. Returns density (kg/m^3), mixture
        heat capacity (J/kg/K), species production (kg/m^3/s) and heat release (W/m^3).
        """
        # Ideal gas law: W in kg/kmol, rho in kg/m^3 and cs in kmol/m^3.
        sum_Yi_Wi = torch.matmul(Ys, self.Ws_recip[:, None])
        W = 1.0 / (sum_Yi_Wi + 1e-30)
        rho = self.P * W / (R * T)
        cs = Ys / self.Ws * rho + 1e-30

        # Choose the NASA-7 branch for each temperature and species.
        logT = torch.log(T)
        is_bigger = T > self.T_mediums
        coeffs = torch.where(is_bigger.unsqueeze(-1),
                             self.coeffs_15[:, 1:8],
                             self.coeffs_15[:, 8:15])

        # Convert molar heat capacities to mass-specific values before mixing.
        cps_mole = R * (
            coeffs[:, :, 0] + T * (
                coeffs[:, :, 1] + T * (
                    coeffs[:, :, 2] + T * (
                        coeffs[:, :, 3] + T * coeffs[:, :, 4]
                    )
                )
            )
        )
        cps = cps_mole * self.Ws_recip
        cp = torch.sum(cps * Ys, dim=-1, keepdim=True)

        # Standard molar enthalpies (J/kmol).
        hs_mole = R * T * (
            coeffs[:, :, 0] + coeffs[:, :, 5] / T + T * (
                coeffs[:, :, 1] / 2.0 + T * (
                    coeffs[:, :, 2] / 3.0 + T * (
                        coeffs[:, :, 3] / 4.0 + T * coeffs[:, :, 4] / 5.0
                    )
                )
            )
        )

        # Standard molar entropies (J/kmol/K).
        ss_mole_R = (
            coeffs[:, :, 0] * logT + coeffs[:, :, 6] + T * (
                coeffs[:, :, 1] + T * (
                    coeffs[:, :, 2] / 2.0 + T * (
                        coeffs[:, :, 3] / 3.0 + T * coeffs[:, :, 4] / 4.0
                    )
                )
            )
        )
        ss_mole = ss_mole_R * R

        # Convert equilibrium constants from pressure to concentration units.
        delta_h0 = torch.matmul(hs_mole, self.nu)
        delta_s0 = torch.matmul(ss_mole, self.nu)
        lnKp = (delta_s0 - delta_h0 / T) / R
        lnKc = lnKp + self.nu_sum * torch.log(self.P_ref / (R * T))

        # Recover dimensional activation energies without detaching their gradients.
        Eas = self.base_Eas.clone()
        if len(self.infer_indices) > 0:
            infer_vals = torch.stack([self.Eas_infer[k] / self.args.scales["Eas"][k] for k in self.infer_indices])
            Eas[self.infer_indices] = infer_vals.view(-1)

        invT = 1.0 / T

        # Forward Arrhenius rates in log space.
        ln_k_high = self.ln_A + self.AbEs[:, 1] * logT - Eas * invT / R
        ln_k_f = ln_k_high.clone()

        # Effective third-body concentrations for three-body and falloff reactions.
        c_M = torch.ones([T.shape[0], self.n_reactions], dtype=dtype, device=device)
        is_threebody_falloff = self.is_three_body_Arrhenius | self.is_falloff
        if torch.any(is_threebody_falloff):
            c_M[:, is_threebody_falloff] = torch.matmul(cs, self.efficiencies_all[is_threebody_falloff, :].T)

        ln_c_M = torch.log(c_M + 1e-30)

        if torch.any(self.is_three_body_Arrhenius):
            mask = self.is_three_body_Arrhenius
            ln_k_f[:, mask] += ln_c_M[:, mask]

        if torch.any(self.is_falloff):
            mask = self.is_falloff
            ln_k_low = self.ln_A_ls[mask] + self.AbE_ls[mask, 1] * logT - self.AbE_ls[mask, 2] * invT / R
            ln_Pr = ln_k_low + ln_c_M[:, mask] - ln_k_high[:, mask]

            # Compute log(Pr / (1 + Pr)) without exponentiating Pr.
            ln_L = ln_Pr - torch.nn.functional.softplus(ln_Pr)
            ln_k_f[:, mask] += ln_L

            # Apply Troe broadening to the corresponding falloff reactions.
            if torch.any(self.is_falloff_Troe):
                t_mask = self.is_falloff_Troe
                coeffs_troe = self.Troe_coeffs[t_mask]
                alpha, T3, T1, T2 = coeffs_troe[:, 0], coeffs_troe[:, 1], coeffs_troe[:, 2], coeffs_troe[:, 3]

                term1 = (1 - alpha) * torch.exp(-T / (T3 + 1e-30)) * self.valid_T3_mask[t_mask]
                term2 = alpha * torch.exp(-T / (T1 + 1e-30)) * self.valid_T1_mask[t_mask]
                term2 = term2 + alpha * (~self.valid_T1_mask[t_mask].bool()).to(dtype)
                Fcent = term1 + term2
                has_T2 = torch.isfinite(T2) & (torch.abs(T2) > 1e-30)
                if torch.any(has_T2):
                    term3 = torch.zeros_like(Fcent)
                    term3[:, has_T2] = torch.exp(-T2[has_T2] / T)
                    Fcent = Fcent + term3
                logFcent = torch.log10(Fcent + 1e-30)

                ln_Pr_troe = ln_Pr[:, self.is_falloff_Troe[self.is_falloff]]
                logPr = ln_Pr_troe / np.log(10.0)

                c = -0.4 - 0.67 * logFcent
                n = 0.75 - 1.27 * logFcent
                d = 0.14
                f = (logPr + c) / (n - d * (logPr + c))
                log_F_troe = logFcent / (1.0 + f * f)
                ln_F_troe = log_F_troe * np.log(10.0)
                ln_k_f[:, t_mask] += ln_F_troe

        # Compute forward and reverse rates of progress in log space.
        log_cs = torch.log(cs + 1e-30)

        ln_rop_f = ln_k_f + torch.matmul(log_cs, self.reaction_orders)
        ln_rop_f = torch.clamp(ln_rop_f, min=-100.0, max=80.0)
        rop_f = torch.exp(ln_rop_f)

        if torch.any(self.is_reversible):
            ln_rop_r_base = torch.matmul(log_cs, self.nu_products)
            ln_rop_r = ln_k_f - lnKc + ln_rop_r_base

            ln_rop_r = torch.clamp(ln_rop_r, min=-100.0, max=80.0)
            rop_r = torch.exp(ln_rop_r) * self.is_rev_float

            rop = rop_f - rop_r
        else:
            rop = rop_f

        # Convert molar production rates to kg/m^3/s.
        omega_dot_mole = torch.matmul(rop, self.nu.T)
        wdot = omega_dot_mole * self.Ws

        # Exothermic reactions contribute positive heat release (W/m^3).
        wTdot = -torch.sum(rop * delta_h0, dim=-1, keepdim=True)

        return rho, cp, wdot, wTdot
