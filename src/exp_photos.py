"""Эксперимент: влияние шумового признака photos. Запуск: python -m src.exp_photos"""
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from src.data import DataModule
from src.data_photos import PhotosDataModule
from src.kernel_regression import NadarayaWatsonRegressor
from src.tracker import ExperimentTracker

PATH = "data/astana_rent_class.csv"
GRID = {"nadarayawatsonregressor__bandwidth":
        [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0],
        "nadarayawatsonregressor__kernel": ["gaussian", "epanechnikov"]}


def run(dm_cls):
    dm = dm_cls(PATH)
    X_train, X_test, y_train, y_test = dm.split()
    search = GridSearchCV(make_pipeline(dm.preprocessor(), NadarayaWatsonRegressor()),
                          GRID, cv=5, scoring="neg_mean_absolute_error").fit(X_train, y_train)
    nw_test = mean_absolute_error(y_test, search.predict(X_test))
    lin = make_pipeline(dm.preprocessor(), LinearRegression())
    lin_cv = -cross_val_score(lin, X_train, y_train, cv=5,
                              scoring="neg_mean_absolute_error").mean()
    lin.fit(X_train, y_train)
    pred = lin.predict(X_test)
    return {"best": search.best_params_, "nw_cv": -search.best_score_, "nw_test": nw_test,
            "lin_cv": lin_cv, "lin_test": mean_absolute_error(y_test, pred),
            "lin_r2": r2_score(y_test, pred), "nw_r2": r2_score(y_test, search.predict(X_test))}


def main():
    tracker = ExperimentTracker()
    base, photos = run(DataModule), run(PhotosDataModule)
    for name, r in [("base", base), ("photos", photos)]:
        print(name, {k: (round(v) if isinstance(v, float) and v > 10 else
                         round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    params = {k.split("__")[1]: v for k, v in photos["best"].items()}
    tracker.log("nw_photos_grid_best", params, {"MAE_cv": photos["nw_cv"]})
    tracker.log("test_nw_photos", params, {"MAE_test": photos["nw_test"], "R2_test": photos["nw_r2"]})
    tracker.log("linear_cv_photos", {}, {"MAE_cv": photos["lin_cv"]})
    tracker.log("test_linear_photos", {}, {"MAE_test": photos["lin_test"], "R2_test": photos["lin_r2"]})
    print("Изменение MAE_cv лучшей NW-модели:",
          round(photos["nw_cv"] - base["nw_cv"]), "тг;",
          "линейной:", round(photos["lin_cv"] - base["lin_cv"]), "тг")


if __name__ == "__main__":
    main()
