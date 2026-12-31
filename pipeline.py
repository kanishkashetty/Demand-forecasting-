"""
Step 11: run every step in order, and only promote a better model.

python pipeline.py            run once
python pipeline.py --serve    run every Monday at 06:00, until you stop it

"""

import argparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prefect import flow, task
from prefect.schedules import Cron

from baseline import baseline_forecast
from check_data import check
from config import LAST_DAY, MODEL_NAME, TRACKING_URI, VALIDATION_FOLDS
from features import build_features
from load import load
from metrics import average, score
from reorder import order_now
from train import HISTORY, PARAMS, fit, forecast

SETTINGS = {**PARAMS, "learning_rate": 0.03}  # chosen on validation in step 7
ROUNDS = 400
MIN_GAIN = 0.001  # a smaller gain could be chance, so it is not worth a new model


@task
def check_files():
    problems = check()
    if problems:
        raise ValueError("; ".join(problems))


# Retry, because another program may have the database open for a moment.
@task(retries=2, retry_delay_seconds=10)
def load_data():
    _, problems = load()
    bad = {name: count for name, count in problems.items() if count}
    if bad:
        raise ValueError(f"bad rows in the data: {bad}")


@task
def make_features():
    print(f"{build_features():,} rows of features")


@task
def validate():
    """Score the candidate on the validation periods, never on the test period."""
    with mlflow.start_run(run_name="candidate") as run:
        mlflow.log_params({**SETTINGS, "rounds": ROUNDS, "history": HISTORY})
        folds = [forecast(fit(c, SETTINGS, ROUNDS), c) for c in VALIDATION_FOLDS]
        model = average([score(df) for df in folds])
        simple = average([score(baseline_forecast(c)) for c in VALIDATION_FOLDS])
        mlflow.log_metrics({f"validation_{k}": v for k, v in model.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in simple.items()})
    return run.info.run_id, model["wape_28d"], simple["wape_28d"]


@task
def champion_error():
    """The champion's validation error, or None if there is no champion yet."""
    client = MlflowClient()
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None
    return client.get_run(version.run_id).data.metrics["validation_wape_28d"]


def is_better(candidate, baseline, champion):
    """The quality gate: beat the baseline, and clearly beat the champion."""
    if candidate >= baseline:
        return False
    return champion is None or candidate < champion - MIN_GAIN


@task
def promote(run_id):
    """Train on every known day, then make this version the champion."""
    with mlflow.start_run(run_id=run_id):
        model = fit(LAST_DAY, SETTINGS, ROUNDS)
        info = mlflow.lightgbm.log_model(model, name="model")
    version = mlflow.register_model(info.model_uri, MODEL_NAME).version
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"version {version} is the new champion")


@task
def make_orders():
    order_now(budget_share=0.8)


@flow(log_prints=True)
def demand_pipeline():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("m5-demand")

    check_files()
    load_data()
    make_features()
    run_id, candidate, baseline = validate()
    champion = champion_error()
    print(f"28-day error: {candidate=:.4f} {baseline=:.4f} {champion=}")

    if is_better(candidate, baseline, champion):
        promote(run_id)
    else:
        print("the candidate is not better, so the champion stays")
    make_orders()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    if parser.parse_args().serve:
        every_monday = Cron("0 6 * * 1", timezone="Asia/Kolkata")
        demand_pipeline.serve(name="weekly", schedule=every_monday)
    else:
        demand_pipeline()
