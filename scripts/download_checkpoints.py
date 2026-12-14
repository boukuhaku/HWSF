"""Download the released checkpoints and check their SHA-256 sums.

python scripts/download_checkpoints.py --output checkpoints                        # strict forward protocol, 2017-2025
python scripts/download_checkpoints.py --release v1.0.0 --output checkpoints_dev  # development configuration, 2019-2025
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/boukuhaku/HWSF/releases/download/{}/"
YEARS = {"v2.0.0": range(2017, 2026), "v1.0.0": range(2019, 2026)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release", choices=sorted(YEARS), default="v2.0.0",
                    help="v2.0.0: strict forward protocol (default); v1.0.0: development configuration")
    ap.add_argument("--output", default="checkpoints")
    ap.add_argument("--years", type=int, nargs="+")
    args = ap.parse_args()
    base = URL.format(args.release)
    years = args.years or list(YEARS[args.release])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(base + "SHA256SUMS", timeout=60) as r:
        sums = dict(line.split()[::-1] for line in r.read().decode().splitlines() if line.strip())
    for year in years:
        name = f"hwsf_{year}.pt"
        path = out / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(base + name, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sums[name]:
            raise SystemExit(f"checksum mismatch for {name}")
        print("ok", path)


if __name__ == "__main__":
    main()
