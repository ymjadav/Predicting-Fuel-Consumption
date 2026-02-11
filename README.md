# Predicting Fuel Consumption

A small, end-to-end machine learning project that predicts fuel consumption based on distance traveled and vehicle load. The model is trained on the UCI Auto MPG dataset, with a simulated distance column added to align with the project requirement that distance is a key predictor.

## Dataset
- Source: UCI Auto MPG dataset
- URL: https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data
- Notes: The original dataset does not include distance traveled. A realistic distance (km) column is simulated using a fixed random seed for reproducibility.

## Project Structure
- data/raw: downloaded dataset
- data/processed: cleaned and engineered dataset
- models: trained model artifacts
- reports: metrics and sample predictions
- src: project scripts

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python src\make_dataset.py
python src\train.py
python src\predict.py --distance-km 150 --load-kg 1300
```

## Outputs
- Trained model: models/fuel_consumption_model.joblib
- Metrics: reports/metrics.json
- Sample predictions: reports/predictions.csv

## Example Prompt Ideas
- Train model using distance and load as predictors.
- Predict fuel consumption for a given distance and load.
- Evaluate model accuracy using MAE, RMSE, and R2.
