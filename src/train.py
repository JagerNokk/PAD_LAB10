"""Воспроизводимое обучение итоговой модели: python -m src.train"""
import json
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline

from src.data import DataModule
from src.kernel_regression import NadarayaWatsonRegressor
from src.tracker import ExperimentTracker

CONFIG = {"data": "data/astana_rent_class.csv", "kernel": "gaussian", "bandwidth": 0.8}


def main():
    dm = DataModule(CONFIG["data"])
    X_train, X_test, y_train, y_test = dm.split()
    model = make_pipeline(dm.preprocessor(),
                          NadarayaWatsonRegressor(bandwidth=CONFIG["bandwidth"],
                                                  kernel=CONFIG["kernel"]))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)}

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/nw_model.joblib")
    Path("reports/metrics.json").write_text(
        json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2),
        encoding="utf-8")
    ExperimentTracker().log("train.py", CONFIG, metrics)
    print({k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
