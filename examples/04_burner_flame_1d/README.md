# 04 · Burner-stabilized H2/O2/Ar flame

Reconstruct temperature and composition at **fixed inlet conditions and fixed kinetics**. Choose synthetic observations with [config.json](config.json) or the included [1 atm measurements](data/knyazkov_1atm/README.md) with [experiment.json](experiment.json).

## Run

Follow the [installation instructions](../../README.md#install), then run from this directory:

```sh
python run_cantera.py
python train_pinn.py --quick
python evaluate.py
```

Remove `--quick` for the configured training budget. Use the same `--config` and `--out` arguments across the three commands to keep studies separate. See [config.json](config.json) for settings and [the shared training loop](../shared/flame_training.py) for the loss weights.

## What is fixed and what is learned?

- [Cantera BurnerFlame](run_cantera.py) solves a 5 mm domain at 1 atm. The feed temperature is 333 K, the inlet velocity is 0.449 m/s and the mole fractions are H2 0.1333, O2 0.0667 and Ar 0.8000. These settings follow the 1 atm case of Knyazkov et al. (2017). The calculation uses the supplied hydrogen mechanism with inert Ar.
- The mass flux is the feed density times the inlet velocity. Unlike the freely propagating flame, no flame speed is fitted. [The PINN](train_pinn.py) constrains the inlet temperature and **total species flux**: `mdot * Y_k(0) + j_k(0) = mdot * Y_k,feed`. Diffusion can make the inlet-plane composition differ from the feed. The redundant Ar flux equation is omitted. Temperature and mass-fraction gradients vanish at the outlet.
- Pretraining uses the complete Cantera temperature and mole-fraction profiles. The physics stage uses temperature and the species in `observed_species` (H2, O2, H2O and OH by default). The network outputs mass fractions for the equations and converts them to mole fractions for comparison with observations. Cantera maxima set the scales in both bases.
- H, O, HO2 and H2O2 measurements are withheld by default, **not** their synthetic pretraining profiles. Changing `asinh_species` changes the residual mapping, not the measured fields. A species can be absent from the observation loss while its balance equation remains active.

## Run with the included measurements

The following commands use the 1 atm profiles of [Knyazkov et al. (2017)](https://doi.org/10.1016/j.proci.2016.07.109). No external files or path edits are required.

```sh
python run_cantera.py --config experiment.json --out outputs-experiment
python train_pinn.py --config experiment.json --out outputs-experiment
python evaluate.py --config experiment.json --out outputs-experiment
```

For a short test, add `--quick` only to the training command. The experimental run uses the native measurement locations rather than the 60 synthetic sample positions.

## Supply your own measurements

Use one condition per directory. Create `measurements/` beside a local copy of the config called `experiment.local.json`. Set `"measurement_directory": "measurements"` and `"noise_fraction": 0`. Make sure the settings under `flame` describe the same condition. Paths are relative to the configuration file.

| File | Required CSV header | Units |
| --- | --- | --- |
| `temperature.csv` | `hab_mm,temperature_K` | Height above burner in mm, temperature in K |
| `species.csv` | `hab_mm,species,mole_fraction` | Height in mm, mechanism name, dimensionless mole fraction, not percent |

Use one row per measurement. Coordinates may differ between profiles and must be within the domain. Blank values and rows marked `missing=true` are skipped. Negative measured signals are retained with a warning, not clipped. Temperatures and all selected training species must be present. Other measured species are optional and used only for evaluation. The synthetic sample count is ignored in this mode.

```sh
python run_cantera.py --config experiment.local.json --out outputs-experiment
python train_pinn.py --config experiment.local.json --out outputs-experiment
python evaluate.py --config experiment.local.json --out outputs-experiment
```

Keep the measurement files unchanged between training and evaluation. In `metrics.json`, `relative_l2_vs_cantera_percent` describes differences from the numerical solution, **not experimental accuracy**. The separate `experiment` section compares PINN and Cantera to data at native measurement positions, with a flag for fields used in training. The PINN is evaluated directly, while Cantera is linearly interpolated. MAE uses kelvin or mole fraction. An improved fit to observed species does not establish better predictions for withheld species.

Please cite the [original experimental study](https://doi.org/10.1016/j.proci.2016.07.109) when using the bundled measurements. See [third-party notices](../../THIRD_PARTY_NOTICES.md) for mechanism sources.
