# Demand forecasting and reordering for one Walmart store

Forecasts the next 28 days of sales for every product in store CA_1, then turns the
forecast into orders that fit a budget. The aim is fewer empty shelves without paying
for stock that does not sell.

## Results

| Test period (last 28 days) | Baseline | Model |
|---|---|---|
| Error per day (WAPE) | 0.868 | **0.730** |
| Error on 28-day totals (WAPE) | 0.342 | **0.283** |
| Bias | **-0.056** | -0.071 |

The model cuts the error on 28-day totals by 17%, but it forecasts about 7% too little,
slightly more than the baseline does.

I compared three settings on three validation periods and chose the one with the lowest
error on 28-day totals. The test period was scored after that choice.

### Orders

Both forecasts get the same budget. The orders are checked against 14 days of real sales.

| Budget | Forecast | Units short | Units left | Sales missed |
|---|---|---|---|---|
| 80% | Baseline | 9,515 | **18,560** | 28,243 |
| 80% | Model | **8,540** | 18,654 | **26,460** |
| 60% | Baseline | **12,303** | 10,913 | **39,836** |
| 60% | Model | 12,441 | **9,479** | 40,750 |

With 80% of the full budget, the model misses 6% less in sales. With 60%, it misses 2% more.

## What the data shows

![Sales per week, per weekday and per department](explore.png)

## Data

Walmart sales from the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition. The Kaggle rules do not allow sharing the data, so it is not in this
repository. Join the competition, download the files and put these three in `data/m5`:
`sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv`.

## Run it

```
pip install -r requirements.txt
python check_data.py
python load.py
python baseline.py
python features.py
python train.py --final --learning-rate 0.03 --rounds 400
python reorder.py --compare
python reorder.py
```

The tests use made-up data, so they need no download: `pytest`

## Assumptions and limits

M5 has no stock levels, delivery times or costs, so I assumed:

- An order must cover 14 days.
- The stock on hand is 5 days of average sales.
- The store pays 70% of the selling price.
- Safety stock aims for about 90% service.

Every product has the same assumed margin, so the choice of which products get safety
stock is arbitrary when money is short. Real costs would fix this.