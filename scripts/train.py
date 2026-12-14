"""Annual refitting of HWSF (Algorithm 1): fit the origins in order and save the checkpoints of the evaluated
target years.

python scripts/train.py --dataset data/dataset.npz --target-years 2017 2018 2019 2020 2021 2022 2023 2024 2025 --output runs/hwsf

Each origin t uses only the records of the years before t. Origins before the first target year are fitted without
the correction networks; they provide the earlier-origin predictions and features that later origins need
(docs/training.md). The default is the strict forward protocol of the paper; --protocol development gives the
development configuration (fixed weights in eq. (6), historical features from the networks of the target year).
Records and checkpoints already present in --output are reused, so an interrupted run can be resumed with the same
protocol.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hwsf.training import PROTOCOLS, fit_origins, load_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, help="training dataset (.npz), see docs/training.md")
    ap.add_argument("--target-years", type=int, nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--protocol", choices=PROTOCOLS, default="strict",
                    help="strict (strict forward protocol, default) or development (development configuration)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = ap.parse_args()
    data = load_dataset(args.dataset)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    t0 = time.time()
    fit_origins(data, args.target_years, args.output, evaluate_from=min(args.target_years), device=args.device, log=log,
                protocol=args.protocol)
    log(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
