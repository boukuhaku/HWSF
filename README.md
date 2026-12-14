<div align="center">

# HWSF: Hierarchical Weather and Sea Surface Temperature Fusion

**Preharvest Municipal Rice Yield Estimation in Japan: Hierarchical Weather Fusion With Prediction Intervals**

[Project page](https://boukuhaku.github.io/hwsf-rice-yield/) ·
[Pretrained models](https://github.com/boukuhaku/HWSF/releases) ·
[Documentation](docs/) ·
[Citation](#citation)

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![license](https://img.shields.io/badge/license-MIT-green)

<img src="assets/fig1_concept.png" width="520" alt="HWSF concept">

</div>

HWSF (Hierarchical Weather and Sea Surface Temperature Fusion) estimates the rice yield (kg/10 a) of every
municipality at the end of July, before the official municipal statistics are published after the harvest. It
combines daily weather, regional climate, recent yield history, seasonal forecasts, and ocean information, and it
gives a prediction interval for each estimate.

- **Hierarchical prediction.** The yield of municipality *i* in prefecture *c* and year *t* is split into a
  prefecture-year level and a centered municipal deviation, $\hat y_{ict}=\hat\mu_{ct}+\hat d_{ict}$, which are
  predicted by separate branches.
- **Strict forward protocol.** For every target year the model is refitted with the records of earlier years only and
  reads only inputs available before July 31, 00:00 JST. The calibration weights of the base prefecture yield and
  every historical feature also come only from earlier years.
- **Prediction intervals.** The residuals of earlier evaluation years calibrate the intervals. Monte Carlo propagation
  of input uncertainty through the trained model gives the input standard uncertainty of each estimate.

## Results

Evaluation with annual refitting on 80 municipalities in Fukui, Ishikawa, Niigata, and Toyama (560 municipality-year
records, 2019–2025), as in Table 4 of the paper. Errors in kg/10 a; bias means estimate minus observation;
ΔRMSE is the RMSE of a method minus that of HWSF with a 95% year-block interval, and Years counts the years in which
HWSF had the lower RMSE.

| Group | Method | RMSE | MAE | Bias | R² | ΔRMSE [95% interval] | Years |
|---|---|---:|---:|---:|---:|---|:---:|
| Historical | PY (previous-year yield) | 20.025 | 15.007 | −0.896 | 0.627 | +6.450 [2.95, 9.09] | 6/7 |
| | MA3 (three-year moving average) | 16.489 | 12.249 | +0.927 | 0.747 | +2.914 [−0.67, 6.07] | 5/7 |
| Local-level | LL (our local-level model) | 14.980 | 11.000 | +1.464 | 0.791 | +1.404 [−2.04, 4.13] | 5/7 |
| | LL-WC (LL with weather correction) | 15.052 | 11.186 | +1.441 | 0.789 | +1.477 [−1.54, 4.02] | 5/7 |
| Machine learning | RF | 17.131 | 13.202 | −1.829 | 0.727 | +3.555 [1.74, 5.89] | 7/7 |
| | XGBoost | 16.951 | 13.203 | −1.758 | 0.733 | +3.376 [2.25, 5.05] | 7/7 |
| | XGBoost, matched inputs | 15.829 | 12.054 | +2.608 | 0.767 | +2.253 [−0.68, 4.78] | 5/7 |
| | Hierarchical XGBoost, matched inputs | 16.617 | 13.417 | +0.750 | 0.743 | +3.041 [1.27, 5.16] | 7/7 |
| | Hierarchical ridge, matched inputs | 24.957 | 18.410 | −4.896 | 0.421 | +11.382 [0.53, 22.58] | 6/7 |
| Neural | Direct network | 19.316 | 15.325 | −1.693 | 0.653 | +5.741 [3.38, 8.27] | 7/7 |
| | Single residual network | 14.390 | 11.385 | +1.759 | 0.807 | +0.815 [0.22, 1.47] | 6/7 |
| | Index-only HWSF | 13.185 | 10.295 | +0.981 | 0.838 | −0.390 [−0.88, 0.03] | 2/7 |
| | HWSF, development configuration | 11.495 | 8.768 | −0.290 | 0.877 | −2.080 [−3.64, −0.49] | 1/7 |
| | **HWSF** | **13.575** | **10.697** | **+1.389** | **0.829** | Reference | |

HWSF reduced the RMSE by 32.21% relative to PY and by 17.67% relative to MA3. Under the strict forward protocol, the
sea surface temperature inputs did not reduce the error, and the forward selection gave the SST-index correction zero
weight from 2017 onward. The development configuration used the evaluation years for its calibration weights and
historical features; it is released for comparison (v1.0.0).

Prediction intervals for the 480 records of 2020–2025 (Table 6 of the paper; coverage in percent, mean width and
mean interval score in kg/10 a):

| Method | 68% Cov. | Width | Score | 90% Cov. | Width | Score | 95% Cov. | Width | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HWSF** | 54.4 | 21.4 | 41.9 | 82.9 | 35.5 | 58.5 | **89.0** | **42.2** | **69.4** |
| HWSF, input-scaled | 54.2 | 21.5 | 42.0 | 83.1 | 35.5 | 58.8 | 89.0 | 42.3 | 69.9 |
| HWSF, split conformal | 51.2 | 20.7 | 42.5 | 78.8 | 32.8 | 62.0 | 87.9 | 41.4 | 74.0 |
| PY | 65.6 | 36.0 | 64.1 | 82.7 | 59.6 | 95.5 | 88.8 | 71.0 | 111.2 |
| MA3 | 66.9 | 29.3 | 53.4 | 85.2 | 48.5 | 85.7 | 89.0 | 57.8 | 110.4 |
| LL | 68.8 | 26.5 | 47.9 | 84.0 | 43.8 | 76.5 | 88.1 | 52.2 | 95.8 |

<p align="center">
  <img src="assets/results_accuracy.png" width="460" alt="Prediction errors by prefecture and year, error decomposition, and predicted versus observed yields">
  <img src="assets/results_intervals.png" width="460" alt="Coverage of the prediction intervals">
</p>

The estimates, input standard uncertainties, prediction intervals, and the PY, MA3, and LL estimates of all records
are in [`results/`](results/). `python scripts/evaluate.py` recomputes the HWSF, PY, MA3, and LL rows and the
reductions, and `python scripts/intervals.py` recomputes the HWSF rows of the interval table
(`--estimates results/baselines_2019_2025.csv --column moving_average_3` for MA3, and likewise `previous_year` and
`local_level`). The estimates of 2017 and 2018, which the paper reports separately, are in
`results/estimates_2017_2018.csv`.

## Model

<img src="assets/fig_base_predictions.png" alt="Base predictions">

**Base predictions.** A regional network maps 26 inputs (latitude, longitude, and the historical April–July monthly
means of six weather variables) to a 16-element regional representation and a scalar regional baseline. An annual-weather network (depthwise temporal convolutions) and a local-weather
network (full-channel temporal convolutions with FiLM regional conditioning) read the daily weather from April 1 to
July 30. The base prefecture yield combines the annual-weather prediction with a fixed-filter prediction, a
weather-and-forecast correction, and an SST-index correction,

$$\mu^0_{ct}=\left(1-\tfrac{w}{4}\right)p^{\mathrm{ann}}_{ct}+\tfrac{w}{4}\,p^{\mathrm{fil}}_{ct}+\lambda_{\mathrm{wf}}\,c^{\mathrm{wf}}_{ct}+\lambda_{\mathrm{SST}}\,c^{\mathrm{SST}}_{t}.$$

Under the strict forward protocol, $(w,\lambda_{\mathrm{wf}},\lambda_{\mathrm{SST}})$ is selected for each target year
on a grid of 125 points with the stored predictions of 2012 to $t-1$ (`hwsf.training.select_weights`); the selected
weights of 2017–2025 are 0.75, 0.25, 0.5, and 0. The development configuration uses 0.875, 0.125, 0.25, and 0.75.
The centered base municipal deviation combines the local-weather prediction with a learned history correction
based on the residuals of the three preceding reference years.

<img src="assets/fig_hierarchical_correction.png" alt="Hierarchical correction">

**Hierarchical correction.** Each municipality is described by 147 features. The prefecture correction network reads
their mean and standard deviation within the prefecture-year (294 values); the municipal correction network reads each
municipality's own features, and its output is centered within the prefecture-year. In the SST-map pathway, the SST
fusion network combines the prefecture hidden representation with the SST-map features and adjusts the prefecture
level again:

$$\hat\mu_{ct}=\mu^0_{ct}+u_{ct}+v_{ct},\qquad \hat d_{ict}=d^0_{ict}+q_{ict}.$$

The final estimate averages six independently initialized weather members. Within each member, the prefecture and
municipal corrections are averaged over five initializations each, and the SST encoding and fusion over ten
initializations (1,777,262 network parameters in total).

<img src="assets/fig_measurement_chain.png" width="640" alt="Measurement chain">

**Uncertainty evaluation.** Four input sources are perturbed in a Monte Carlo simulation with 1024 draws per target
year: the spatial representativeness of the weather inputs, the OISST error, and the reporting resolution of the SST
indices and of the reference-year yields. The SD of the draws is the input standard uncertainty $u^{\mathrm{in}}$. The
interval of each record is $\hat y\pm z_{1-\alpha/2}\,\sigma_t$ with $\sigma_t$ the root mean square of the errors of
the earlier evaluation years. The input-scaled variant multiplies the half-width by $\kappa=\max(u^{\mathrm{in}},1)$;
it did not improve the interval score.

## Installation

```bash
git clone https://github.com/boukuhaku/HWSF.git
cd HWSF
pip install -e .            # Python >= 3.10, PyTorch >= 2.0, NumPy, SciPy, pandas
```

A CUDA GPU is optional; inference and the Monte Carlo propagation also run on the CPU.

## Pretrained models

One checkpoint per target year, each fitted with the records of the years before it (target year *t*, training years
2008 to *t* − 1):

| Release | Protocol | Target years | Checkpoints |
|---|---|---|---|
| [v2.0.0](https://github.com/boukuhaku/HWSF/releases/tag/v2.0.0) | strict forward protocol (results of the paper) | 2017–2025 | `hwsf_2017.pt` … `hwsf_2025.pt` |
| [v1.0.0](https://github.com/boukuhaku/HWSF/releases/tag/v1.0.0) | development configuration | 2019–2025 | `hwsf_2019.pt` … `hwsf_2025.pt` |

Download them from the [release page](https://github.com/boukuhaku/HWSF/releases) or with
`python scripts/download_checkpoints.py` (add `--release v1.0.0` for the development configuration). The checkpoints
of v2.0.0 reproduce the estimates in `results/`, and those of v1.0.0 the estimates in `results/development/`, up to
the rounding of the tables to four decimals. The checkpoints of v2.0.0 store the weights of eq. (6) of their target
year.

## Quick start

```python
from hwsf import HWSF
from hwsf.training import load_dataset
from hwsf.training.dataset import target_year_inputs

model = HWSF.from_checkpoint("checkpoints/hwsf_2025.pt")          # add device="cuda" to use a GPU
inputs = target_year_inputs(load_dataset("data/dataset.npz"), 2025)  # see docs/data.md and docs/training.md
out = model.predict(inputs, return_components=True)
out["estimate"]                 # municipal estimates (kg/10 a), in the municipality order of the model
out["prefecture_level"]         # predicted prefecture-year levels
out["municipal_deviation"]      # predicted municipal deviations (centered within each prefecture)
out["base_prefecture_yield"]    # base prefecture yield of each weather member, and the other components
```

Input standard uncertainty by Monte Carlo propagation:

```python
from hwsf import uncertainty

sources = uncertainty.load_sources("data/uncertainty_2025.npz")    # representativeness and OISST error SDs
mc = uncertainty.propagate(model, inputs, sources, draws=1024)
mc["input_standard_uncertainty"]                                    # u_in of each municipality
```

Command-line tools:

```bash
python scripts/download_checkpoints.py --output checkpoints
python scripts/predict.py --checkpoint checkpoints/hwsf_2025.pt --dataset data/dataset.npz --year 2025 --output estimates_2025.csv
python scripts/propagate.py --checkpoint checkpoints/hwsf_2025.pt --dataset data/dataset.npz --year 2025 \
    --sources data/uncertainty_2025.npz --draws 1024 --output u_in_2025.csv
python scripts/evaluate.py      # errors of the published estimates in results/ and the comparison with PY, MA3, and LL
python scripts/intervals.py     # prediction intervals and their coverage
```

## Data

HWSF reads only information available before the cutoff of July 31, 00:00 JST. Apart from the MAFF yields of the
evaluation records in [`results/`](results/), the source data are not redistributed here; [docs/data.md](docs/data.md)
describes how to obtain them and the expected input format.

| Input | Provider |
|---|---|
| Municipal rice yields (reference values) | Ministry of Agriculture, Forestry and Fisheries of Japan (MAFF), crop statistics |
| Daily weather (1-km grid, one representative point per municipality) | NARO agro-meteorological grid data (registration required) |
| SST maps | NOAA OISST v2.1 |
| SST indices | NOAA CPC (Niño 1+2, 3, 4, 3.4), JMA (NINO.WEST) |
| Seasonal forecasts | NCEP CFSv2, July runs |
| Prefecture weather for fitting the SST-index correction | NASA POWER |

## Training

`scripts/train.py` refits HWSF for each target year following the three stages of Algorithm 1 in the paper: base
networks and historical features, the prefecture and municipal correction networks, and the SST encoder pretraining
and SST fusion networks. The origins are fitted in increasing order, because later origins use the predictions and
features that earlier origins made for their own year; see [docs/training.md](docs/training.md). The default is the
strict forward protocol of the paper, in which the weights of eq. (6) are selected from earlier years and every
historical feature of a training year comes from the networks of that year; `--protocol development` gives the
development configuration ([docs/reproduce.md](docs/reproduce.md)).

```bash
python scripts/prepare_dataset.py ... --output data/dataset.npz        # from the source data, see docs/data.md
python scripts/train.py --dataset data/dataset.npz --target-years 2017 2018 2019 2020 2021 2022 2023 2024 2025 --output runs/hwsf
```

## Repository structure

```
hwsf/
  nn/networks.py      regional, annual-weather, local-weather (FiLM), history, correction, and SST networks
  calibration.py      fixed-filter prediction, weather-and-forecast correction, SST-index correction
  model.py            HWSF for one target year: base predictions, hierarchical correction, SST-map pathway
  data.py             daily weather channels, weather summaries, model inputs
  prepare.py          preparation of the inputs from the source data
  uncertainty.py      Monte Carlo propagation of input uncertainty and prediction intervals
  evaluation.py       RMSE, MAE, bias, R^2, and the MSE decomposition
  training/           training dataset, fitting routines, and the annual refitting of Algorithm 1
scripts/              prepare_dataset, train, predict, propagate, evaluate, intervals, download_checkpoints
results/              estimates, input standard uncertainties, prediction intervals, and PY, MA3, and LL estimates;
                      development/ holds the tables of the development configuration
docs/                 data, model, training, and reproduction notes
tests/                unit tests on synthetic inputs
```

## Citation

If you use this code, please cite the paper (manuscript under review):

```bibtex
@article{hwsf,
  title   = {Preharvest Municipal Rice Yield Estimation in Japan: Hierarchical Weather Fusion With Prediction Intervals},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The pretrained models are derived from NARO agro-meteorological
grid data; use them in accordance with the NARO terms of use.

## Acknowledgments

We thank the providers of the data used by HWSF: MAFF, NARO, NOAA (OISST, CPC, NCEP CFSv2), JMA, NASA POWER, and the
Ministry of Land, Infrastructure, Transport and Tourism (administrative boundaries).
