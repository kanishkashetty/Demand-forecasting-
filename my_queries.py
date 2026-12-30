import duckdb

con = duckdb.connect("m5.duckdb", read_only=True)

print(
    con.sql("""
    select item_id, sum(units) as total
    from daily
    where day <= 1941
    group by item_id
    order by total desc
    limit 10
""").df()
)

print(
    con.sql("""
    select count(*) as all_rows, count(units) as known_sales
    from daily
""").df()
)

print(
    con.sql("""
    select *
    from daily
    where item_id = 'FOODS_3_090' and day in (1940, 1942)
    order by day
""")
    .df()
    .T.to_string()
)
