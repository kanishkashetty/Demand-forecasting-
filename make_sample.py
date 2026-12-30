"""Write made-up files in the M5 format, for tests and for trying the code.

python make_sample.py --items 60
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEPARTMENTS = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOUSEHOLD_1"]
DAYS = 1969  # 1941 days with sales, then 28 days to forecast


def make_sample(folder, items=60, seed=0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2011-01-29", periods=DAYS)
    week = 11101 + np.arange(DAYS) // 7  # made-up week numbers, one per 7 days
    events = np.where(rng.random(DAYS) < 0.03, "SampleEvent", None)
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": week,
            "weekday": dates.day_name(),
            "wday": np.arange(DAYS) % 7 + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, DAYS + 1)],
            "event_name_1": events,
            "event_type_1": np.where(events == "SampleEvent", "Cultural", None),
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": (dates.day <= 10).astype(int),
            "snap_TX": 0,
            "snap_WI": 0,
        }
    )
    calendar.to_csv(folder / "calendar.csv", index=False)

    weekday = np.array([1.35, 1.25, 0.9, 0.85, 0.85, 0.9, 1.1])[np.arange(DAYS) % 7]
    season = 1 + 0.15 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365)
    rows, prices = [], []
    for i in range(items):
        department = DEPARTMENTS[i % len(DEPARTMENTS)]
        item = f"{department}_{i + 1:03d}"
        start = 0 if rng.random() < 0.6 else int(rng.integers(1, 150)) * 7
        price = np.full(DAYS, round(float(rng.uniform(1, 12)), 2))
        for sale_start in rng.integers(0, DAYS // 7, 12) * 7:
            price[sale_start : sale_start + 7] *= 0.8
        level = rng.lognormal(0.3, 1.0) * np.exp(
            np.cumsum(rng.normal(0, 0.012, DAYS)) * 0.5
        )
        mean = level * weekday * season * (price / price.max()) ** -2
        mean *= np.where(events == "SampleEvent", 1.3, 1)
        sales = rng.poisson(rng.gamma(3, mean / 3))
        sales[:start] = 0
        ids = [f"{item}_CA_1_evaluation", item, department, department[:-2], "CA_1"]
        rows.append([*ids, "CA", *sales[:1941]])
        for w in range(start // 7, (DAYS - 1) // 7 + 1):
            prices.append(["CA_1", item, 11101 + w, round(price[w * 7], 2)])

    id_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    days = [f"d_{i}" for i in range(1, 1942)]
    pd.DataFrame(rows, columns=id_columns + days).to_csv(
        folder / "sales_train_evaluation.csv", index=False
    )
    pd.DataFrame(
        prices, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]
    ).to_csv(folder / "sell_prices.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=60)
    parser.add_argument("--folder", default="data/sample")
    args = parser.parse_args()
    make_sample(args.folder, args.items)
    print(f"made-up data written to {args.folder}")
