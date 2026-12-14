# 02 · Hydrogen/air counterflow diffusion flame

Infer the pressure-gradient eigenvalue **Lambda** (Pa/m²) while reconstructing the axial velocity `u`, radial velocity gradient `V`, temperature and species mass fractions.

## Run

Follow the [installation instructions](../../README.md#install), then run from this directory:

```sh
python run_cantera.py
python train_pinn.py --quick
python evaluate.py
```

Remove `--quick` for the configured training budget. Use the same `--config` and `--out` arguments across the three commands to keep studies separate. See [config.json](config.json) for settings and [the shared training loop](../shared/flame_training.py) for the loss weights.

## Physical setup

[Cantera](run_cantera.py) solves a 20 mm gap at 1 atm with a pure H2 stream on the left and air on the right. Both streams enter at 300 K. The default fuel and oxidizer mass fluxes are 0.1549 and 0.5860 kg/(m² s), respectively. Enter positive mass fluxes for both opposing streams.

[The PINN](train_pinn.py) uses 20 synthetic sample locations by default. Both endpoint states are also constrained by separate, noise-free penalties. Lambda enters the radial momentum balance; it is not an observation. The trainable scalar is initialized at -10,000 Pa/m² and scaled internally by 1e-5. The code compares its dimensional final value to the Cantera eigenvalue.

For a fixed-weight control, set `adaptive_weights` to `false`. Keep the sampling, seed and residual mapping unchanged when comparing the two runs. The physical equations are in [flame_physics.py](../shared/flame_physics.py).
