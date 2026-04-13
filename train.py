import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main() -> None:
    data_path = Path("wine+quality") / "winequality-red.csv"
    df = pd.read_csv(data_path, sep=";")

    x = df.drop(columns=["quality"])
    y = df["quality"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    metrics = {"mse": mse, "r2": r2}
    Path("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.to_pickle(model, "model.pkl")

    print(f"MSE: {mse:.6f}")
    print(f"R-squared: {r2:.6f}")


if __name__ == "__main__":
    main()
