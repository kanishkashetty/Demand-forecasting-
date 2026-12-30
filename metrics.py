"""How we score a forecast. Every model uses the same three numbers."""

import pandas as pd


def score(df, column="forecast"):
    """df has one row per product and day, with units and a forecast column."""
    error = df[column] - df["units"]
    total = df["units"].sum()
    by_product = df.groupby("item_id")[["units", column]].sum()
    product_error = (by_product[column] - by_product["units"]).abs().sum()
    return {
        # Daily error as a share of sales.
        "wape": float(error.abs().sum() / total),
        # The same on each product's 28-day total, which matters for ordering.
        "wape_28d": float(product_error / total),
        # Above 0: we forecast too much. Below 0: too little.
        "bias": float(error.sum() / total),
    }


def average(scores):
    return pd.DataFrame(scores).mean().to_dict()
