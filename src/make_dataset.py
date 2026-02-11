import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import (
    AUTO_MPG_RAW_NAME,
    AUTO_MPG_URL,
    PROCESSED_NAME,
    PROCESSED_DIR,
    RAW_DIR,
)


def download_raw_data(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(AUTO_MPG_URL, timeout=30)
    response.raise_for_status()
    dest.write_bytes(response.content)


def load_raw_data(path: Path) -> pd.DataFrame:
    columns = [
        "mpg",
        "cylinders",
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year",
        "origin",
        "car_name",
    ]
    df = pd.read_fwf(
        path,
        names=columns,
        na_values="?",
    )
    return df.dropna().reset_index(drop=True)


def make_distance_km(rng: np.random.Generator, weight_kg: np.ndarray) -> np.ndarray:
    base = rng.uniform(20, 400, size=weight_kg.shape[0])
    weight_factor = (weight_kg - weight_kg.mean()) / weight_kg.mean()
    distance_km = base * (1 + 0.05 * weight_factor)
    return np.clip(distance_km, 20, None)


def main() -> None:
    raw_path = RAW_DIR / AUTO_MPG_RAW_NAME
    processed_path = PROCESSED_DIR / PROCESSED_NAME

    if not raw_path.exists():
        download_raw_data(raw_path)

    df = load_raw_data(raw_path)

    weight_kg = df["weight"].to_numpy() * 0.453592
    rng = np.random.default_rng(42)
    distance_km = make_distance_km(rng, weight_kg)

    liters_per_100km = 235.215 / df["mpg"].to_numpy()
    fuel_consumed_liters = (distance_km / 100) * liters_per_100km

    out_df = pd.DataFrame(
        {
            "distance_km": distance_km,
            "load_kg": weight_kg,
            "fuel_consumed_liters": fuel_consumed_liters,
        }
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(processed_path, index=False)

    summary = {
        "rows": int(out_df.shape[0]),
        "distance_km_min": float(out_df["distance_km"].min()),
        "distance_km_max": float(out_df["distance_km"].max()),
        "load_kg_min": float(out_df["load_kg"].min()),
        "load_kg_max": float(out_df["load_kg"].max()),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
