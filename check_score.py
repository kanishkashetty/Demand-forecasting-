import pandas as pd

from metrics import score

df = pd.DataFrame(
    {
        "item_id": ["a", "a", "a"],  # the same product on two days
        "units": [0, 0, 10],  # sold
        "forecast": [0, 0, 0],
    }
)
print(score(df))
