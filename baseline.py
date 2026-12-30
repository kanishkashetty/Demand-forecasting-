"""Step 5: the simple forecast that the model has to beat.

Each day gets the sales of the same weekday in the last known week.
"""

import duckdb

from config import DB_PATH, HORIZON, TEST_FOLD, VALIDATION_FOLDS
from metrics import average, score

BASELINE_SQL = """
select f.item_id, f.day, f.units, coalesce(p.units, 0) as forecast
from daily f
left join daily p
  on p.item_id = f.item_id
 -- Go back in whole weeks until we land on or before the last known day.
 and p.day = f.day - 7 * cast(ceil((f.day - {cutoff}) / 7.0) as integer)
where f.day > {cutoff} and f.day <= {cutoff} + {horizon}
"""


def baseline_forecast(cutoff, db_path=DB_PATH):
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.sql(BASELINE_SQL.format(cutoff=cutoff, horizon=HORIZON)).df()


if __name__ == "__main__":
    folds = [score(baseline_forecast(cutoff)) for cutoff in VALIDATION_FOLDS]
    print("validation:", {k: round(v, 3) for k, v in average(folds).items()})
    test = score(baseline_forecast(TEST_FOLD))
    print("test:      ", {k: round(v, 3) for k, v in test.items()})
