# 01 · Zero-dimensional hydrogen/air autoignition

**Question.** Given sparse full-state samples of an adiabatic, homogeneous constant-pressure reactor, can a PINN estimate the activation energy of reaction 1 and reconstruct its time history of temperature and composition?

## Run

Install dependencies from the [repository root](../../README.md). From this example directory:

```sh
python run_cantera.py --out outputs-full
python train_pinn.py --out outputs-full
python evaluate.py --out outputs-full
```

Use a fresh output directory for each run. Reusing a directory replaces that stage's files. Add `--quick` to the training command for 3 pretraining and 3 physics steps with 16 collocation points. Full defaults are 30,000 steps per stage and 200 collocation points. The smoke figures are not scientific benchmarks.

## Modify a case

Copy `config.json`, change (for example) `equivalence_ratio` to 0.9, then pass the same `--config my_case.json --out outputs-lean` to each command. Default: 960 K, 1 atm, stoichiometric H2/air, 2 ms, Li hydrogen mechanism (9 species). Forward integration uses CVODE with rtol 1e-3 and atol 1e-15; 50 advance calls per saved interval. The mechanism, reactor type and inferred reaction are fixed in this example. The first reaction index in Python is 0; energy units are J/kmol.

The network receives 40 sparse labels by default: select the largest absolute temperature gradients on the reference grid first, then evenly spaced indices among the remaining points. Each label contains temperature and all mass fractions. The complete synthetic trajectory supplies scaling maxima and the temperature decoder bounds; it is not an independent experimental test. If a changed condition does not ignite within the time window, revisit the duration before interpreting an inferred parameter.

## Model and mapping

The gated tanh MLP (five hidden layers, width 64, random weight factorization) predicts bounded temperature and normalized softplus mass fractions. Physics training uses differentiable density, heat capacity, species production and heat release from the archived gas model. Fixed weights are 1 for each scaled equation and 100 for each observation component. The initial activation energy is 6e7 J/kmol. Stages share network weights; the physics stage initializes a fresh Adam optimizer.

- In `config.json`, set `strategy` to `Mixed` and edit `asinh_species` to choose which species residuals to compress. Names are case-sensitive and must match the mechanism. For example, `"asinh_species": ["H", "OH"]` compresses only H and OH; temperature and all other species remain linear. An empty list disables compression. The scale for each observed field is 5 divided by its reference maximum.
- `AllLinear` and `AllAsinh` ignore the list and select no fields or all fields (including temperature), respectively.
- Both stages use the same observation residual: subtract the observation from the prediction, multiply the difference by the field scale, then apply `asinh(z / epsilon)` only to the selected fields. Predictions and observations are never transformed separately.

## Outputs and checks

| File | Meaning |
|---|---|
| `reference.npz`, `reference.json` | Time in seconds, fields in order T (K) then species mass fractions in mechanism order; physical settings and mechanism checksum |
| `observations.csv` | Exact grid indices, sample times and training labels |
| `final.pt`, `run.json` | Final network weights, dimensional activation energy, decoder bounds, configuration, seed and final physics step |
| `prediction.npz` | Predictions on the reference grid from that same final step |
| `metrics.json`, `profiles.png` | Field-wise 100 times the Euclidean error norm divided by the reference norm, absolute relative activation-energy error (%), and four representative profiles |

Only CPU smoke tests are claimed. Full scientific runs should be evaluated for convergence and repeated across seeds. From the repository root, run `python -m unittest discover -s tests` for the lightweight checks.
