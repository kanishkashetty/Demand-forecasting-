"""Step 12: forecast questions over the web.

python api.py
Then open http://127.0.0.1:8000/forecast/FOODS_3_090
"""

import os

import mlflow
from flask import Flask, jsonify
from waitress import serve

from config import LAST_DAY, MODEL_NAME, TRACKING_URI
from train import forecast


def champion_forecasts():
    """The champion's forecast for every product, for the next 28 days."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@champion")
    return forecast(model, LAST_DAY)


def create_app(forecasts):
    app = Flask(__name__)
    products = dict(list(forecasts.groupby("item_id")))

    @app.get("/")
    def home():
        return jsonify(try_these=["/health", "/forecast/FOODS_1_001"])

    @app.get("/forecast/<item_id>")
    def item_forecast(item_id):
        if item_id not in products:
            return jsonify(error=f"no product called {item_id}"), 404
        rows = products[item_id]
        days = [
            {"date": f"{date:%Y-%m-%d}", "units": round(units, 1)}
            for date, units in zip(rows["date"], rows["forecast"], strict=True)
        ]
        total = round(float(rows["forecast"].sum()), 1)
        return jsonify(item_id=item_id, total_units=total, days=days)

    return app


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    web_app = create_app(champion_forecasts())
    print(f"ready on http://{host}:8000")
    serve(web_app, host=host, port=8000)
