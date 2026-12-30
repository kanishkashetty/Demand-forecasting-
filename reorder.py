"""Step 9: turn the forecast into orders that fit a budget.

M5 has no stock levels, delivery times or costs, so the four values below are
assumptions. Change them, and list them in your README.
"""

import argparse

import mlflow
import numpy as np
import pandas as pd
import pulp

from baseline import baseline_forecast
from config import (
    FORECASTS_PATH,
    LAST_DAY,
    MODEL_NAME,
    TEST_FOLD,
    TRACKING_URI,
    VALIDATION_FOLDS,
)
from train import forecast

COVER_DAYS = 14  # an order must last 7 days of delivery plus 7 until the next one
STOCK_DAYS = 5  # stock on hand today, in days of average sales
COST_SHARE = 0.7  # what the store pays, as a share of the selling price
SERVICE_Z = 1.28  # safety stock for about 90% service


def product_table(future, errors):
    """One row per product: what we need, what we have and what it costs."""
    window = future[future["day"] < future["day"].min() + COVER_DAYS]
    table = window.groupby(["item_id", "dept_code"], as_index=False).agg(
        demand=("forecast", "sum"), price=("price", "last"), daily=("mean_28", "last")
    )
    # Spread of past 14-day errors = how wrong we usually are for this product.
    table["safety"] = SERVICE_Z * table["item_id"].map(errors).fillna(0)
    table["stock"] = (table["daily"].fillna(0) * STOCK_DAYS).round()
    table["cost"] = table["price"] * COST_SHARE
    table["need"] = (table["demand"] - table["stock"]).clip(lower=0)
    spare = (table["stock"] - table["demand"]).clip(lower=0)
    table["extra"] = (table["safety"] - spare).clip(lower=0)
    return table


def window_errors(forecasts):
    """Typical size of the error on a 14-day total, per product."""
    parts = []
    for df in forecasts:
        block = (df["day"] - df["day"].min()) // COVER_DAYS
        totals = df.groupby(["item_id", block])[["units", "forecast"]].sum()
        parts.append(totals["units"] - totals["forecast"])
    errors = pd.concat(parts)
    return np.sqrt((errors**2).groupby(level="item_id").mean())


def optimise(table, budget, min_share=0.5):
    """Spend the budget where it earns the most margin.

    Decide:      units of expected demand and of safety stock to buy per product
    Maximise:    margin, where a safety unit counts less because it may not sell
    Subject to:  total cost <= budget, and at least min_share of each
                 department's expected need is covered
    """
    problem = pulp.LpProblem("reorder", pulp.LpMaximize)
    margin = table["price"] - table["cost"]
    base, extra = {}, {}
    for i, row in table.iterrows():
        base[i] = problem.add_variable(f"base_{i}", 0, row["need"])
        extra[i] = problem.add_variable(f"extra_{i}", 0, row["extra"])

    problem += pulp.lpSum(margin[i] * (base[i] + 0.3 * extra[i]) for i in base)
    problem += (
        pulp.lpSum(table["cost"][i] * (base[i] + extra[i]) for i in base) <= budget,
        "budget",
    )
    for dept, rows in table.groupby("dept_code"):
        problem += (
            pulp.lpSum(base[i] for i in rows.index) >= min_share * rows["need"].sum(),
            f"department_{dept}",
        )
    if not problem.solve(pulp.HiGHS(msg=False)).has_solution:
        raise SystemExit("No solution: the budget is too small for the minimum share.")

    order = [base[i].value() + extra[i].value() for i in table.index]
    # Whole units, rounded down so that we never pass the budget.
    result = table.assign(order=np.floor(np.array(order) + 1e-6).astype(int))
    return result, problem.get_constraint_by_name("budget").pi


def full_cost(table):
    return float((table["cost"] * (table["need"] + table["extra"])).sum())


def past_forecasts():
    """The validation and test forecasts that train.py --final saved."""
    df = pd.read_parquet(FORECASTS_PATH)
    return {cutoff: rows for cutoff, rows in df.groupby("cutoff")}


def compare(budget_share):
    """Order with each forecast on the test period, then check against real sales."""
    saved = past_forecasts()
    past = [saved[cutoff] for cutoff in VALIDATION_FOLDS]
    model_future = saved[TEST_FOLD]
    simple_past = [baseline_forecast(c) for c in VALIDATION_FOLDS]
    simple_future = model_future.drop(columns="forecast").merge(
        baseline_forecast(TEST_FOLD)[["item_id", "day", "forecast"]]
    )
    tables = {
        "baseline": product_table(simple_future, window_errors(simple_past)),
        "model": product_table(model_future, window_errors(past)),
    }
    # The same money for both, so only the forecast differs.
    budget = budget_share * full_cost(tables["model"])
    first_days = model_future[model_future["day"] <= TEST_FOLD + COVER_DAYS]
    sold = first_days.groupby("item_id")["units"].sum()

    print(f"budget: {budget:,.0f}")
    print(f"{'':<10}{'units short':>12}{'units left':>12}{'sales missed':>14}")
    for name, table in tables.items():
        plan, _ = optimise(table, budget)
        gap = plan["item_id"].map(sold) - plan["stock"] - plan["order"]
        short, left = gap.clip(lower=0), (-gap).clip(lower=0)
        missed = (short * plan["price"]).sum()
        print(f"{name:<10}{short.sum():>12,.0f}{left.sum():>12,.0f}{missed:>14,.0f}")


def order_now(budget_share):
    """Use the registered model to order for the days after the data ends."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@champion")
    errors = window_errors(past_forecasts().values())
    table = product_table(forecast(model, LAST_DAY), errors)
    budget = budget_share * full_cost(table)
    plan, value = optimise(table, budget)
    columns = ["item_id", "demand", "safety", "stock", "order", "cost"]
    plan[columns].round(2).to_csv("orders.csv", index=False)
    print(f"budget {budget:,.0f}, spent {(plan['order'] * plan['cost']).sum():,.0f}")
    print(f"one more unit of budget would add {value:.2f} of margin")
    print("saved orders.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-share", type=float, default=0.8)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    (compare if args.compare else order_now)(args.budget_share)
