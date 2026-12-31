"""Step 13:
python monitor.py                  #check the latest period
python monitor.py --simulate 1.5   #pretend customers bought 50% more
"""

import argparse

import pandas as pd

from config import FORECASTS_PATH, TEST_FOLD, VALIDATION_FOLDS
from metrics import average, score

MAX_ERROR_GROWTH = 1.25  # alarm if the error is 25% higher than usual
MAX_BIAS = 0.10  # alarm if we forecast 10% too much or too little


def find_alarms(usual, latest):
    alarms = []
    if latest["wape_28d"] > usual["wape_28d"] * MAX_ERROR_GROWTH:
        alarms.append("the error is much higher than usual")
    if abs(latest["bias"]) > MAX_BIAS:
        direction = "much" if latest["bias"] > 0 else "little"
        alarms.append(f"we forecast too {direction}")
    return alarms


def main(simulate):
    saved = pd.read_parquet(FORECASTS_PATH)
    folds = {cutoff: rows for cutoff, rows in saved.groupby("cutoff")}
    usual = average([score(folds[cutoff]) for cutoff in VALIDATION_FOLDS])

    recent = folds[TEST_FOLD]
    latest = score(recent.assign(units=recent["units"] * simulate))

    print(f"{'':<10}{'usual':>8}{'latest':>8}")
    for name in ("wape_28d", "bias"):
        print(f"{name:<10}{usual[name]:>8.3f}{latest[name]:>8.3f}")

    alarms = find_alarms(usual, latest)
    for alarm in alarms:
        print(f"ALARM: {alarm}")
    print("look at the data, then retrain" if alarms else "ok: no action needed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", type=float, default=1.0)
    main(parser.parse_args().simulate)
