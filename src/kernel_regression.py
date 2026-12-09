"""Ядерная регрессия Надарая — Ватсона, совместимая со scikit-learn."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import pairwise_distances
from sklearn.utils.validation import check_array, check_is_fitted

KERNELS = {
    "gaussian": lambda r: np.exp(-r ** 2 / 2),
    "epanechnikov": lambda r: np.clip(1 - r ** 2, 0, None),
    "triangular": lambda r: np.clip(1 - np.abs(r), 0, None),
    "rectangular": lambda r: (np.abs(r) <= 1).astype(float),
}


class NadarayaWatsonRegressor(RegressorMixin, BaseEstimator):
    """a(x) = sum_i K(rho(x, x_i) / h) * y_i / sum_i K(rho(x, x_i) / h).

    Постоянные множители ядер опущены: в формуле они сокращаются.
    """

    def __init__(self, bandwidth=1.0, kernel="gaussian", metric="euclidean"):
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.metric = metric

    def fit(self, X, y):
        if self.kernel not in KERNELS:
            raise ValueError(f"Неизвестное ядро: {self.kernel}")
        self.X_ = check_array(X)
        self.y_ = np.asarray(y, dtype=float)
        self.y_mean_ = self.y_.mean()
        self.n_features_in_ = self.X_.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "X_")
        X = check_array(X)
        dist = pairwise_distances(X, self.X_, metric=self.metric)
        w = KERNELS[self.kernel](dist / self.bandwidth)
        w_sum = w.sum(axis=1)
        pred = np.full(X.shape[0], self.y_mean_)
        ok = w_sum > 0  # в окно попал хотя бы один объект
        pred[ok] = (w[ok] @ self.y_) / w_sum[ok]
        return pred
