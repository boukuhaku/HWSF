"""Errors of HWSF over the evaluation records: overall, by year, by prefecture, the MSE decomposition (eq. 3), and the
comparison with the previous-year yield (PY), the three-year moving average (MA3), and the local-level model (LL).

python scripts/evaluate.py
python scripts/evaluate.py --estimates results/development/estimates_2019_2025.csv --baselines none
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hwsf.evaluation import metrics, mse_decomposition, summary_table  # noqa: E402

BASELINES = {"previous_year": "PY", "moving_average_3": "MA3", "local_level": "LL"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--estimates", default="results/estimates_2019_2025.csv")
    ap.add_argument("--baselines", default="results/baselines_2019_2025.csv", help="CSV of PY, MA3, and LL, or none")
    ap.add_argument("--column", default="estimate", help="prediction column to score")
    args = ap.parse_args()
    frame = pd.read_csv(args.estimates, dtype={"area_code": str})
    pd.set_option("display.float_format", "{:.3f}".format)
    print("Overall\n", summary_table(frame, args.column, "observed_yield").to_string(index=False), "\n")
    print("By year\n", summary_table(frame, args.column, "observed_yield", by="year").to_string(index=False), "\n")
    print("By prefecture\n", summary_table(frame, args.column, "observed_yield", by="prefecture").to_string(index=False), "\n")
    d = mse_decomposition(frame, args.column, "observed_yield")
    print(f"MSE decomposition: prefecture-year {d['prefecture_year']:.3f}, municipal {d['municipal']:.3f} (kg/10a)^2\n")
    if args.baselines.lower() == "none":
        return
    base = pd.read_csv(args.baselines, dtype={"area_code": str})
    keys = ["prefecture", "area_code", "year"]
    m = frame[keys + ["observed_yield", args.column]].merge(base.drop(columns="observed_yield"), on=keys, validate="one_to_one")
    hwsf = metrics(m.observed_yield, m[args.column])["rmse"]
    rows = [dict(method="HWSF", **metrics(m.observed_yield, m[args.column]), rmse_reduction_by_hwsf=float("nan"))]
    for col, name in BASELINES.items():
        r = metrics(m.observed_yield, m[col])
        rows.append(dict(method=name, **r, rmse_reduction_by_hwsf=100 * (1 - hwsf / r["rmse"])))
    print(f"Comparison over {len(m)} records (rmse_reduction_by_hwsf in percent)\n",
          pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
