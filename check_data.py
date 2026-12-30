"""Step 2: check that you have the right Walmart files before using them."""

import csv
import sys

from config import DATA_DIR

EXPECTED = {
    "sales_train_evaluation.csv": ["item_id", "store_id", "d_1", "d_1941"],
    "calendar.csv": ["date", "wm_yr_wk", "d", "event_name_1", "snap_CA"],
    "sell_prices.csv": ["store_id", "item_id", "wm_yr_wk", "sell_price"],
}


def header(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return next(csv.reader(file), [])


def check(folder=DATA_DIR):
    problems = []
    for name, columns in EXPECTED.items():
        path = folder / name
        if not path.exists():
            problems.append(f"{name} is not in {folder}")
            continue
        missing = [column for column in columns if column not in header(path)]
        if missing:
            problems.append(f"{name} has no column {', '.join(missing)}")

    # A different Walmart dataset, with weekly totals per store, is easy to mix up.
    for path in folder.glob("*.csv"):
        if "Weekly_Sales" in header(path):
            problems.append(f"{path.name} is the weekly store dataset, not M5")
    return problems


if __name__ == "__main__":
    found = check()
    if found:
        print("\n".join(f"PROBLEM: {problem}" for problem in found))
        sys.exit("Download the files again from the M5 Forecasting - Accuracy page.")
    print("All three M5 files are here, with the right columns.")
