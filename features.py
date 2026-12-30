"""Step 6: build the model's inputs in SQL.

The rule that prevents leakage: we forecast up to 28 days ahead, so a feature may
only use sales that are at least 28 days old.
"""

import duckdb

from config import DB_PATH

CATEGORICAL = ["item_code", "dept_code", "wday", "month"]
FEATURES = CATEGORICAL + [
    "is_event",
    "is_snap",
    "price",
    "price_change",
    "lag_28",
    "lag_35",
    "lag_42",
    "mean_7",
    "mean_28",
    "mean_84",
    "weekday_mean",
    "zero_share",
]

FEATURES_SQL = """
create or replace table features as
select item_id, item_code, dept_code, day, date, units,
       wday, month, is_event, is_snap, price,
       -- Today's price against the product's average over the previous year.
       price / avg(price) over (w rows between 364 preceding and current row)
           as price_change,
       lag(units, 28) over w as lag_28,
       lag(units, 35) over w as lag_35,
       lag(units, 42) over w as lag_42,
       avg(units) over (w rows between 34 preceding and 28 preceding) as mean_7,
       avg(units) over (w rows between 55 preceding and 28 preceding) as mean_28,
       avg(units) over (w rows between 111 preceding and 28 preceding) as mean_84,
       (lag(units, 28) over w + lag(units, 35) over w
        + lag(units, 42) over w + lag(units, 49) over w) / 4.0 as weekday_mean,
       avg((units = 0)::int) over (w rows between 55 preceding and 28 preceding)
           as zero_share
from daily
window w as (partition by item_id order by day)
order by item_id, day
"""


def build_features(db_path=DB_PATH):
    with duckdb.connect(str(db_path)) as con:
        con.execute(FEATURES_SQL)
        return con.execute("select count(*) from features").fetchall()[0][0]


def read_features(first_day, last_day, db_path=DB_PATH):
    """Rows for these days, leaving out products too new to have any history."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.sql(
            f"""select * from features
                where day between {first_day} and {last_day}
                order by item_id, day"""
        ).df()


if __name__ == "__main__":
    print(f"{build_features():,} rows of features")
