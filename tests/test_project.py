"""Run on a small made-up sample, so nobody needs the Kaggle files to test."""

import duckdb
import pandas as pd
import pytest

from baseline import baseline_forecast
from check_data import check
from features import FEATURES, build_features, read_features
from load import load
from make_sample import make_sample
from metrics import score
from monitor import find_alarms
from pipeline import is_better
from reorder import optimise


@pytest.fixture(scope="module", name="db")
def fixture_db(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sample")
    make_sample(folder, items=8)
    path = folder / "test.duckdb"
    _, problems = load(folder, path)
    assert not any(problems.values()), problems
    build_features(path)
    return path


def test_score():
    df = pd.DataFrame(
        {"item_id": ["a", "a"], "units": [10, 10], "forecast": [12.0, 8.0]}
    )
    assert score(df) == pytest.approx({"wape": 0.2, "wape_28d": 0.0, "bias": 0.0})


def test_baseline_repeats_the_last_known_week(db):
    result = baseline_forecast(1913, db).set_index(["item_id", "day"])["forecast"]
    with duckdb.connect(str(db), read_only=True) as con:
        item, units = con.execute(
            "select item_id, units from daily where day = 1907 order by item_id"
        ).fetchall()[0]
    assert [result[item, day] for day in (1914, 1921, 1935)] == [units] * 3


def test_features_never_see_the_forecast_period(db):
    before = read_features(1914, 1941, db)[FEATURES]
    with duckdb.connect(str(db)) as con:
        con.execute("update daily set units = 9999 where day > 1913")
    build_features(db)
    after = read_features(1914, 1941, db)[FEATURES]
    pd.testing.assert_frame_equal(before, after)


def test_orders_stay_inside_the_budget():
    table = pd.DataFrame(
        {
            "item_id": ["a", "b"],
            "dept_code": [0, 1],
            "price": [10.0, 5.0],
            "cost": [7.0, 4.0],
            "need": [10.0, 10.0],
            "extra": [2.0, 2.0],
        }
    )
    plan, _ = optimise(table, budget=80)
    assert (plan["order"] * plan["cost"]).sum() <= 80
    assert plan["order"].tolist()[1] >= 5  # half of department 1's need


def test_check_data_spots_the_wrong_walmart_file(tmp_path):
    make_sample(tmp_path, items=2)
    assert check(tmp_path) == []
    (tmp_path / "calendar.csv").unlink()
    (tmp_path / "Walmart.csv").write_text("Store,Date,Weekly_Sales,Holiday_Flag\n")
    problems = " ".join(check(tmp_path))
    assert "calendar.csv is not in" in problems and "not M5" in problems


def test_monitor_warns_only_when_the_forecast_gets_worse():
    usual = {"wape_28d": 0.28, "bias": -0.03}
    assert find_alarms(usual, {"wape_28d": 0.29, "bias": -0.07}) == []
    assert len(find_alarms(usual, {"wape_28d": 0.43, "bias": -0.38})) == 2


def test_only_a_better_model_becomes_champion():
    assert is_better(candidate=0.25, baseline=0.35, champion=0.28)
    assert not is_better(candidate=0.28, baseline=0.35, champion=0.28)
    assert not is_better(candidate=0.40, baseline=0.35, champion=None)
