import numpy as np
import pytest
from src.kernel_regression import NadarayaWatsonRegressor

X = np.array([[1], [2], [3], [4]])
y = np.array([10, 12, 20, 22])


def test_lecture_example():
    model = NadarayaWatsonRegressor(bandwidth=1).fit(X, y)
    assert model.predict([[2]])[0] == pytest.approx(14.13, abs=0.01)


def test_wide_window_gives_mean():
    model = NadarayaWatsonRegressor(bandwidth=1000).fit(X, y)
    assert model.predict([[2]])[0] == pytest.approx(y.mean(), abs=0.01)


def test_empty_window_falls_back_to_mean():
    model = NadarayaWatsonRegressor(bandwidth=0.1, kernel="epanechnikov").fit(X, y)
    assert model.predict([[10]])[0] == pytest.approx(y.mean())
