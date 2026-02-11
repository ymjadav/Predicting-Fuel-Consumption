import argparse

import joblib
import pandas as pd

from config import MODEL_DIR, MODEL_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict fuel consumption.")
    parser.add_argument("--distance-km", type=float, required=True)
    parser.add_argument("--load-kg", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = MODEL_DIR / MODEL_NAME
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run train.py first.")

    model = joblib.load(model_path)
    features = pd.DataFrame(
        {
            "distance_km": [args.distance_km],
            "load_kg": [args.load_kg],
        }
    )
    prediction = model.predict(features)[0]
    print(f"Predicted fuel consumed (liters): {prediction:.2f}")


if __name__ == "__main__":
    main()
