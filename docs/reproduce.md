# Reproducing the paper

The results of the paper use the strict forward protocol (release v2.0.0, tables in `results/`). The development
configuration (release v1.0.0, tables in `results/development/`) is reported in the paper for comparison.

## 1. Tables from the published estimates (no data needed)

| File | Content |
|---|---|
| `results/estimates_2019_2025.csv` | 560 municipality-year records of 2019–2025: observed MAFF yield, HWSF estimate, input standard uncertainty (1024 joint Monte Carlo draws) |
| `results/estimates_2017_2018.csv` | 160 records of 2017 and 2018, which the paper reports separately |
| `results/baselines_2019_2025.csv` | estimates of PY (previous-year yield), MA3 (three-year moving average), and LL (local-level model) |
| `results/prediction_intervals_2020_2025.csv` | constant-scale intervals of eq. (12) at 68%, 90%, and 95% for the 480 records of 2020–2025 |
| `results/development/` | estimates and input-scaled intervals of the development configuration |

```bash
python scripts/evaluate.py       # RMSE 13.575, MAE 10.697, bias +1.389, R^2 0.829; by year and prefecture; MSE decomposition;
                                 # PY 20.025, MA3 16.489, LL 14.980; RMSE reductions 32.21% (PY) and 17.67% (MA3)
python scripts/intervals.py      # 95%: 427/480 = 89.0% coverage, mean width 42.2, interval score 69.4 (and 90%, 68%)
python scripts/intervals.py --estimates results/baselines_2019_2025.csv --column moving_average_3   # MA3: width 57.8
python scripts/evaluate.py --estimates results/development/estimates_2019_2025.csv --baselines none  # RMSE 11.495
```

`scripts/intervals.py` also reports the input-scaled, split conformal, input-scaled conformal, and year-block conformal
intervals of the paper.

## 2. Estimates from the released checkpoints

With the training dataset of [training.md](training.md) (built from the source data with `scripts/prepare_dataset.py`):

```bash
python scripts/download_checkpoints.py --output checkpoints
for y in 2017 2018 2019 2020 2021 2022 2023 2024 2025; do
  python scripts/predict.py --checkpoint checkpoints/hwsf_$y.pt --dataset data/dataset.npz --year $y --output estimates_$y.csv
done
```

The checkpoints reproduce the estimates in `results/` up to their rounding to four decimals.
`python scripts/download_checkpoints.py --release v1.0.0 --output checkpoints_dev` gives the checkpoints of the
development configuration (2019–2025), which reproduce `results/development/estimates_2019_2025.csv` in the same way.

## 3. Input standard uncertainty

```bash
python scripts/propagate.py --checkpoint checkpoints/hwsf_2025.pt --dataset data/dataset.npz --year 2025 \
    --sources data/uncertainty_2025.npz --draws 1024 --device cuda --output u_in_2025.csv
```

The random streams are fixed per target year, draw, and source, so the draws are reproducible. Other scenarios of the
uncertainty budget: `--scenario coherent` (full correlation within each source), `block14`, `weather`, `sst-maps`,
`sst-indices`, `yields`, and `temperature`.

## 4. Retraining

```bash
# strict forward protocol (default): origin 2011 (first stage only), then origins 2012..2025
python scripts/train.py --dataset data/dataset.npz --target-years 2017 2018 2019 2020 2021 2022 2023 2024 2025 --output runs/hwsf
# development configuration
python scripts/train.py --dataset data/dataset.npz --target-years 2019 2020 2021 2022 2023 2024 2025 --output runs/hwsf_dev --protocol development
```

Retraining follows the recipe of the paper with the same seeds and update schedules. GPU kernels and the order of
floating-point reductions can differ between machines, so retrained weights can differ slightly from the released
ones.

### Retraining check of the development configuration (release v1.0.0)

* **One origin, earlier-origin records from the released runs.** Refitting the target year 2025 (378 s on an
  RTX 4050 Laptop GPU) gave estimates that differ from the released ones by at most 0.026 kg/10 a (mean absolute
  difference 0.008 kg/10 a); the RMSE of the 80 records is 13.235 kg/10 a (released: 13.241).
* **All origins from scratch.** Running `scripts/train.py --protocol development` for the origins 2012–2025
  (42 minutes on the same GPU) selected the same numbers of regional-network updates as the released runs in every
  origin and both member groups. Over the 560 records of 2019–2025, the retrained estimates differ from the released
  ones by at most 0.16 kg/10 a (mean absolute difference 0.04 kg/10 a); their RMSE is 11.500 kg/10 a (released: 11.495).
