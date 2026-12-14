# 03 · Freely propagating hydrogen/air flame

Estimate **laminar flame speed** from sparse thermochemical profiles. Neither the velocity field nor the flame speed is supplied to the network as a training label.

## Run

Follow the [installation instructions](../../README.md#install), then run from this directory:

```sh
python run_cantera.py
python train_pinn.py --quick
python evaluate.py
```

Remove `--quick` for the configured training budget. Use the same `--config` and `--out` arguments across the three commands to keep studies separate. See [config.json](config.json) for settings and [the shared training loop](../shared/flame_training.py) for the loss weights.

## Physical setup

[Cantera FreeFlame](run_cantera.py) solves a stoichiometric mixture at 300 K and 1 atm on a 20 mm domain. Set `flame.equivalence_ratio` to change the mixture. The reference speed is the unburned-gas velocity in the flame-fixed frame.

[The PINN](train_pinn.py) predicts temperature and mass fractions. The inlet state is prescribed, outlet gradients vanish, and observations locate the flame within the domain. The inferred speed starts at 0.60 m/s and sets the mass flux. Velocity is reconstructed as `u = rho_in * sL / rho`, so its error can reflect both density and speed errors.

## Noise study

Use 60 sample positions and set `noise_fraction` to 0, 0.01, 0.02, 0.03 or 0.04. Each synthetic value is multiplied by `1 + noise_fraction * z`, where each draw of `z` is standard normal. For paired runs, retain the seed and sample count. Use different seeds to measure variability. Noisy observations are neither clipped nor renormalized. The predicted mass fractions remain nonnegative and sum to one.
