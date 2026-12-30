"""Steps 7 and 8: test the model over time, then train and register the final one."""

import argparse

import lightgbm as lgb
import mlflow
import pandas as pd
from mlflow import MlflowClient

from baseline import baseline_forecast
from config import (
    FORECASTS_PATH,
    HORIZON,
    LAST_DAY,
    MODEL_NAME,
    TEST_FOLD,
    TRACKING_URI,
    VALIDATION_FOLDS,
)
from features import CATEGORICAL, FEATURES, read_features
from metrics import average, score

HISTORY = 730  # train on the last two years before the cutoff

PARAMS = {
    # Tweedie suits sales data: many zeros and a few large numbers.
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "verbose": -1,
}


def fit(cutoff, params, rounds):
    """Train on the days up to the cutoff, and nothing after it."""
    train = read_features(cutoff - HISTORY + 1, cutoff).dropna(subset=["lag_28"])
    data = lgb.Dataset(
        train[FEATURES].astype(float), train["units"], categorical_feature=CATEGORICAL
    )
    return lgb.train(params, data, num_boost_round=rounds)


def forecast(model, cutoff):
    future = read_features(cutoff + 1, cutoff + HORIZON)
    future["forecast"] = model.predict(future[FEATURES].astype(float))
    return future


def main(params, rounds, final):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("m5-demand")
    with mlflow.start_run(run_name="final" if final else "validation"):
        mlflow.log_params({**params, "rounds": rounds, "history": HISTORY})

        past = {c: forecast(fit(c, params, rounds), c) for c in VALIDATION_FOLDS}
        validation = average([score(df) for df in past.values()])
        simple = average([score(baseline_forecast(c)) for c in VALIDATION_FOLDS])
        mlflow.log_metrics({f"validation_{k}": v for k, v in validation.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in simple.items()})
        show("validation", validation, simple)
        if not final:
            return

        # Look at the test period once, after you have chosen the settings.
        past[TEST_FOLD] = forecast(fit(TEST_FOLD, params, rounds), TEST_FOLD)
        test = score(past[TEST_FOLD])
        simple_test = score(baseline_forecast(TEST_FOLD))
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        show("test", test, simple_test)
        if test["wape_28d"] >= simple_test["wape_28d"]:
            raise SystemExit("The model does not beat the baseline: not registering.")

        # reorder.py uses these forecasts to measure how wrong we usually are.
        pd.concat(past, names=["cutoff"]).reset_index("cutoff").to_parquet(
            FORECASTS_PATH, index=False
        )

        # The final model learns from every known day.
        model = fit(LAST_DAY, params, rounds)
        info = mlflow.lightgbm.log_model(model, name="model")
        version = mlflow.register_model(info.model_uri, MODEL_NAME).version
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
        print(f"registered {MODEL_NAME} version {version} as champion")


def show(period, model, simple):
    print(f"\n{period:<12}{'baseline':>10}{'model':>10}")
    for name, value in model.items():
        print(f"{name:<12}{simple[name]:>10.3f}{value:>10.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--leaves", type=int, default=PARAMS["num_leaves"])
    parser.add_argument("--learning-rate", type=float, default=PARAMS["learning_rate"])
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    chosen = {
        **PARAMS,
        "num_leaves": args.leaves,
        "learning_rate": args.learning_rate,
    }
    main(chosen, args.rounds, args.final)
