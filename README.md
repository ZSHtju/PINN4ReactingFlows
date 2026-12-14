# PINN4ReactingFlows

PINN4ReactingFlows builds on [DeepXDE](https://github.com/lululxvi/deepxde) and draws on [FlamePINN-1D](https://github.com/CAME-THU/FlamePINN-1D) for the formulation of one-dimensional flame problems. We thank the developers of both projects for making their work openly available.

Reconstruct hydrogen combustion fields from sparse observations using physics-informed neural networks (PINNs) with detailed chemical kinetics. Each example starts with a Cantera solution and ends with a comparison of the trained fields and the reference profiles.

The first three examples infer one physical parameter along with the fields. The burner example keeps the inlet and kinetics fixed and shows how to assimilate measurements of only some species.

## Choose an example

| Example | Observations during physics training | Task |
| --- | --- | --- |
| [01 · Constant-pressure autoignition](examples/01_autoignition_0d/README.md) | Temperature and all mass fractions at 40 times | Infer the activation energy of H + O2 ⇌ O + OH and reconstruct ignition histories |
| [02 · Counterflow diffusion flame](examples/02_counterflow_1d/README.md) | Axial velocity, radial velocity gradient, temperature and all mass fractions at 20 positions | Infer the pressure-gradient eigenvalue and reconstruct the flow and flame structure |
| [03 · Freely propagating premixed flame](examples/03_free_flame_1d/README.md) | Temperature and all mass fractions at 60 positions; optional noise | Infer the laminar flame speed and recover velocity from mass conservation |
| [04 · Burner-stabilized premixed flame](examples/04_burner_flame_1d/README.md) | Temperature and mole fractions of H2, O2, H2O and OH | Reconstruct the full composition at a prescribed mass flux; optionally compare H, O, HO2 and H2O2 with withheld measurements |

All examples use synthetic observations by default. To run the burner case with the **included 1 atm experimental profiles** from [Knyazkov et al. (2017)](https://doi.org/10.1016/j.proci.2016.07.109), use [experiment.json](examples/04_burner_flame_1d/experiment.json) as shown below. The examples illustrate the methodology rather than reproducing the paper's multi-seed statistics.

## Install

With Python 3.12, install the [dependencies](requirements.txt) from the repository root:

```sh
python -m pip install -r requirements.txt
```

## First run

Start with autoignition. Replace the directory in the first line to run any other case.

```sh
cd examples/01_autoignition_0d
python run_cantera.py
python train_pinn.py --quick
python evaluate.py
```

Open `outputs/profiles.png` and `outputs/metrics.json`. **Quick mode checks execution only.** It runs three pretraining steps and three physics steps with 16 collocation points. Large errors are expected. In 1D, the weight update period is shortened to two steps to exercise adaptive balancing.

For a full run, stay in the example directory and use a separate output directory:

```sh
python run_cantera.py --out outputs-full
python train_pinn.py --out outputs-full
python evaluate.py --out outputs-full
```

The default is 30,000 steps per stage. Each command accepts `--config path/to/case.json` and `--out path/to/run`. Use the same paths for all three steps. Start a new directory for each seed or configuration: rerunning a stage replaces its output files. Run the forward solver again after changing the physical conditions or mechanism.

## Experimental burner case

From the repository root:

```sh
cd examples/04_burner_flame_1d
python run_cantera.py --config experiment.json --out outputs-experiment
python train_pinn.py --config experiment.json --out outputs-experiment
python evaluate.py --config experiment.json --out outputs-experiment
```

Add `--quick` to the training command for a short test. Physics training uses the measured temperature and the H2, O2, H2O and OH mole fractions. The [data notes](examples/04_burner_flame_1d/data/knyazkov_1atm/README.md) describe the withheld measurements, units and missing values.

## Supported reaction types

The differentiable [PINN gas model](examples/shared/gasmodel.py) implements the four gas-phase rate laws below. **A mechanism that loads in Cantera is not necessarily compatible with the PINN.**

| Implemented rate law | Cantera `reaction_type` | Reactions in each bundled mechanism |
| --- | --- | ---: |
| Elementary Arrhenius | `Arrhenius` | 15 |
| Three-body Arrhenius | `three-body-Arrhenius` | 4 |
| Lindemann falloff | `falloff-Lindemann` | 0 |
| Troe falloff | `falloff-Troe` | 2 |

For three-body and falloff reactions, the model reads the species-specific and default collision efficiencies from the mechanism. Neither bundled mechanism exercises the Lindemann implementation.

**Not supported:** SRI falloff, chemically activated reactions, pressure-dependent Arrhenius (PLOG), Chebyshev rates, Blowers-Masel rates, surface reactions and other rate laws not listed above. The current implementation also requires positive Arrhenius pre-exponential factors.

Before training with a new mechanism, check the reaction types and compare species production rates and heat release against Cantera at representative states. The PINN may not report an explicit error for every unsupported rate law.

## Configure a study

Edit the example's `config.json` or create a separate configuration. The following fields have the same meaning across examples:

| Setting | Meaning |
| --- | --- |
| `observations` | Number of synthetic sample locations. Half are chosen by largest absolute temperature gradient, the rest by uniform index spacing on the remaining grid. |
| `strategy` | `AllLinear`, `AllAsinh` or `Mixed` |
| `asinh_species` | Case-sensitive list of species to compress under `Mixed`. Temperature, flow and other species remain linear. |
| `epsilon` | Positive transition scale for inverse hyperbolic sine compression |
| `seed` | Initialization and training random seed; also controls synthetic noise in 1D |
| `pretrain_steps`, `physics_steps`, `collocation_points` | Training budgets and number of interior points for the differential equations |

In 1D, set `noise_fraction` to `0.01` for 1% multiplicative Gaussian noise on the synthetic observations, or `adaptive_weights` to `false` for fixed weights. The noise is not applied to the reference solution or the boundary targets. Do not add synthetic noise in experimental mode.

### How the loss is formed

The network predicts temperature and nonnegative mass fractions that sum to one. Counterflow also predicts the flow variables. For each observation, the code first forms the physical difference, then scales it, then applies the selected mapping:

```python
residual = prediction - observation
scaled = residual * field_scale
mapped = torch.where(use_asinh, torch.asinh(scaled / epsilon), scaled)
```

Pretraining fits data only. Physics training adds the governing equations with differentiable thermodynamics and chemistry, and in 1D, transport and boundary losses. The same mapping rule applies to the **scaled equation residuals**. Boundary penalties in 1D are separate linear constraints. The initial weights are 1 per equation loss and 100 per observation or boundary loss. The 1D examples optionally update weights from gradient norms at the last shared hidden layer.

The full Cantera trajectory or profile supplies the field scales, including scales for unmeasured species. The burner network is also pretrained on all Cantera fields. Thus withholding an experimental species does not mean the model has never seen a simulated profile for that species.

## Outputs

| Files | Contents |
| --- | --- |
| `reference.npz`, `reference.json` | Cantera solution, physical settings, version and mechanism checksum |
| `observations.csv` | Labels used during physics training |
| `history.csv` (1D) | Logged training losses and parameter estimates where applicable |
| `final.pt`, `run.json` | Final checkpoint and run metadata |
| `prediction.npz` | Full-grid predictions from the final physics step |
| `metrics.json`, `profiles.png` | Quantitative comparisons and selected profiles |

Field errors against Cantera are relative Euclidean norms on the saved grid, reported in percent without grid-spacing weights. Parameter errors are absolute relative errors in percent. In experimental mode, the burner report separates comparisons with Cantera from comparisons with measurements. These are single runs, not averages over seeds.

## Code and tests

Each folder contains its own forward solver, training entry point, evaluation entry point and configuration. [Shared modules](examples/shared/) implement the [network](examples/shared/network.py), [gas model](examples/shared/gasmodel.py), [sampling](examples/shared/sampling.py), [1D equations](examples/shared/flame_physics.py) and [1D training loop](examples/shared/flame_training.py). The gas model targets the supplied hydrogen mechanisms. Changing fuel or substituting another mechanism requires checking the supported reaction types, transport data and field grouping.

From the repository root:

```sh
python -m unittest discover -s tests -v
```

The tests include short CPU runs, a check of the burner observation split, and comparisons of differentiable gas properties with Cantera. They do not establish convergence or publication-level accuracy.

## Related paper

Shenghui Zhong, Weixian Luo, Yakun Xiao, Kang Pan, Zheng Xu, Wang Han and Longfei Chen. **Physics-informed inverse modeling of stiff reacting flows via field-dependent residual mapping: A case study on the hydrogen fuel.** *Combustion and Flame* (accepted).

The [hydrogen/air mechanism](mechanisms/h2_li_19.yaml) and its [argon variant](mechanisms/h2_li_19_ar.yaml) use the hydrogen kinetics of [Li et al. (2004)](https://doi.org/10.1002/kin.20026). See [third-party notices](THIRD_PARTY_NOTICES.md) for the Ar species data, related software and experimental data attribution.
