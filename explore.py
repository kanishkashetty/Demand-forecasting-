"""Step 4: three pictures and one number to know before modelling."""

import duckdb
import matplotlib.pyplot as plt

from config import DB_PATH, LAST_DAY

BLUE = "#257de0"
GREEN = "#008a17"
LIGHT_GREEN = "#8fcf9a"
VIOLET = "#6a4ce2"
LIGHT_VIOLET = "#b5a8f0"


def main():
    with duckdb.connect(DB_PATH, read_only=True) as con:
        past = f"from daily where day <= {LAST_DAY}"
        zero = con.execute(f"select avg((units = 0)::int) {past}").fetchall()[0][0]
        weekly = con.sql(
            f"""select date_trunc('week', date) as week, sum(units) as units {past}
                group by 1 having count(distinct date) = 7 order by 1"""
        ).df()
        weekday = con.sql(
            f"""select dayname(date) as name, sum(units) / count(distinct date) as units
                {past} group by 1, isodow(date) order by isodow(date)"""
        ).df()
        department = con.sql(
            f"select dept_id, sum(units) as units {past} group by 1 order by 2"
        ).df()

    print(f"{zero:.0%} of product-days have zero sales")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")

    axes[0].plot(weekly["week"], weekly["units"], color=BLUE)
    axes[0].set_title("Units sold per week")

    weekend = weekday["name"].isin(["Saturday", "Sunday"])
    day_colors = [GREEN if is_weekend else LIGHT_GREEN for is_weekend in weekend]
    axes[1].bar(weekday["name"].str[:3], weekday["units"], color=day_colors)
    axes[1].set_title("Average units per weekday")

    biggest = department["units"] == department["units"].max()
    dept_colors = [VIOLET if is_biggest else LIGHT_VIOLET for is_biggest in biggest]
    axes[2].barh(department["dept_id"], department["units"], color=dept_colors)
    axes[2].set_title("Units per department")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    figure.savefig("explore.png", dpi=120)
    print("saved explore.png")


if __name__ == "__main__":
    main()
