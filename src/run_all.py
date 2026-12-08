"""Run the whole cold-start example end to end:  python src/run_all.py

Options:
  --max-items N   use a random subset of N new items (quick test)
  --bonus         also run the pretrained Chronos-Bolt model (needs: pip install chronos-forecasting)
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import charts  # noqa: E402
import data_prep  # noqa: E402
import experiment  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--bonus", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    print("1/3  Building monthly data for Walmart store CA_1 ...")
    monthly = data_prep.build()
    print(f"     {monthly.item_id.nunique()} items, {monthly.month.min():%b %Y} - {monthly.month.max():%b %Y}")

    approaches = ["baseline", "local", "global", "prophet"] + (["chronos"] if args.bonus else [])
    print(f"2/3  Running cold-start experiment ({', '.join(approaches)}) ...")
    res, runtime, n_items = experiment.run(monthly, approaches, max_items=args.max_items)
    (HERE / "results").mkdir(exist_ok=True)
    res.to_parquet(HERE / "results" / "forecasts.parquet")

    print("3/3  Summarising and drawing charts ...")
    s, out = charts.make_all(res, runtime)
    print(f"\nNew items tested: {n_items}")
    print("Overall error (WAPE):", {k: f"{v:.0%}" for k, v in out["overall"].items()})
    print(f"Done in {time.time() - t0:.0f}s. Charts in src/figures/, numbers in src/results/summary.csv")


if __name__ == "__main__":
    main()
