import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from config import (
    METRICS_NAME,
    MODEL_DIR,
    MODEL_NAME,
    PREDICTIONS_NAME,
    PROCESSED_DIR,
    PROCESSED_NAME,
    REPORT_DIR,
)


def save_plots(
    y_true: pd.Series,
    y_pred: np.ndarray,
    report_dir: Path,
    metrics: dict[str, float],
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.75, s=40, edgecolors="white", linewidths=0.5)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#666666")
    fit = np.polyfit(y_true.to_numpy(), y_pred, 1)
    fit_line = np.poly1d(fit)
    plt.plot([min_val, max_val], fit_line([min_val, max_val]), color="#1f77b4")
    plt.xlabel("Actual fuel (liters)")
    plt.ylabel("Predicted fuel (liters)")
    plt.title("Actual vs Predicted")
    stats_text = (
        f"MAE: {metrics['mae']:.2f}\n"
        f"RMSE: {metrics['rmse']:.2f}\n"
        f"R2: {metrics['r2']:.3f}"
    )
    plt.text(
        0.05,
        0.95,
        stats_text,
        transform=plt.gca().transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )
    plt.tight_layout()
    plt.savefig(report_dir / "actual_vs_predicted.png", dpi=200)
    plt.close()

    residuals = y_true.to_numpy() - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(y_pred, residuals, alpha=0.7, s=35, edgecolors="white", linewidths=0.5)
    axes[0].axhline(0, color="#666666", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted fuel (liters)")
    axes[0].set_ylabel("Residual (liters)")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=24, color="#4c72b0", alpha=0.9, edgecolor="white")
    axes[1].set_xlabel("Residual (liters)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")
    fig.suptitle("Residual Diagnostics", y=1.02)
    plt.tight_layout()
    plt.savefig(report_dir / "residuals.png", dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    data_path = PROCESSED_DIR / PROCESSED_NAME
    if not data_path.exists():
        raise FileNotFoundError("Processed dataset not found. Run make_dataset.py first.")

    df = pd.read_csv(data_path)
    features = ["distance_km", "load_kg"]
    target = "fuel_consumed_liters"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), features)]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": float(r2_score(y_test, preds)),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / MODEL_NAME
    joblib.dump(model, model_path)

    metrics_path = REPORT_DIR / METRICS_NAME
    metrics_path.write_text(json.dumps(metrics, indent=2))

    sample = X_test.copy()
    sample["actual_fuel_liters"] = y_test
    sample["predicted_fuel_liters"] = preds
    sample.to_csv(REPORT_DIR / PREDICTIONS_NAME, index=False)

    save_plots(y_test, preds, REPORT_DIR, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
