"""Step 3: turn the Kaggle files into one clean daily table in DuckDB."""

import duckdb

from config import DATA_DIR, DB_PATH, LAST_DAY, STORE

# The sales file has one column per day (d_1, d_2, ...). UNPIVOT makes it one row
# per product and day. The 28 days after LAST_DAY have no sales yet: we keep them
# as empty rows, because those are the days to forecast.
DAILY_SQL = """
create or replace table daily as
with sales as (
    unpivot (
        select * exclude (id, dept_id, cat_id, store_id, state_id)
        from read_csv('{folder}/sales_train_evaluation.csv')
        where store_id = '{store}'
    )
    on columns('^d_[0-9]+$') into name d value units
),
products as (
    select item_id, dept_id, cat_id,
           row_number() over (order by item_id) - 1 as item_code,
           dense_rank() over (order by dept_id) - 1 as dept_code
    from read_csv('{folder}/sales_train_evaluation.csv')
    where store_id = '{store}'
),
prices as (
    select item_id, wm_yr_wk, sell_price
    from read_csv('{folder}/sell_prices.csv')
    where store_id = '{store}'
),
first_week as (
    select item_id, min(wm_yr_wk) as wm_yr_wk from prices group by item_id
),
days as (
    select *, cast(substr(d, 3) as integer) as day
    from read_csv('{folder}/calendar.csv')
)
select p.item_id, p.dept_id, p.cat_id, p.item_code, p.dept_code,
       c.day, cast(c.date as date) as date, c.wday, c.month,
       cast(c.event_name_1 is not null as integer) as is_event,
       c.snap_{state} as is_snap,
       -- If a later week has no price, reuse the last one, so no days go missing.
       last_value(pr.sell_price ignore nulls)
           over (partition by p.item_id order by c.day) as price,
       s.units
from products p
-- Before its first price the store did not sell the product, so skip those days.
join first_week f on f.item_id = p.item_id
join days c on c.wm_yr_wk >= f.wm_yr_wk
left join prices pr on pr.item_id = p.item_id and pr.wm_yr_wk = c.wm_yr_wk
left join sales s on s.item_id = p.item_id and s.d = c.d
order by p.item_id, c.day
"""

# Each query counts bad rows, so every answer must be 0.
CHECKS = {
    "duplicate rows": """select count(*) from (
        select 1 from daily group by item_id, day having count(*) > 1)""",
    "negative sales": "select count(*) from daily where units < 0",
    "missing past sales": f"""select count(*) from daily
        where day <= {LAST_DAY} and units is null""",
    "zero or negative prices": "select count(*) from daily where price <= 0",
    "missing days": """select count(*) from (
        select day - lag(day) over (partition by item_id order by day) as gap
        from daily) where gap > 1""",
}


def load(folder=DATA_DIR, db_path=DB_PATH, store=STORE):
    with duckdb.connect(str(db_path)) as con:
        con.execute(DAILY_SQL.format(folder=folder, store=store, state=store[:2]))
        problems = {name: con.execute(q).fetchall()[0][0] for name, q in CHECKS.items()}
        summary = con.sql(
            """select count(distinct item_id) products, count(*) row_count,
                      min(date) first_day, max(date) last_day from daily"""
        ).df()
    return summary, problems


if __name__ == "__main__":
    table_summary, found = load()
    print(table_summary.to_string(index=False))
    for check, count in found.items():
        print(f"{'ok   ' if count == 0 else 'CHECK'} {check}: {count}")
