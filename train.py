import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"


def load_data() -> pd.DataFrame:
    """Load wine quality dataset as a dataframe."""
    return pd.read_csv(DATA_URL, sep=";")


def train_and_evaluate() -> dict:
    data = load_data()
    X = data.drop(columns=["quality"])
    y = data["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    joblib.dump(model, "model.pkl")

    metrics = {"mse": mse, "r2": r2}
    Path("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    metrics = train_and_evaluate()
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Rsquared: {metrics['r2']:.6f}")
