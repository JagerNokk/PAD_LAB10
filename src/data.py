"""Загрузка данных, разбиение и предобработка для ЛР 10."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DataModule:
    """Отвечает за всё, что связано с данными: чтение, разбиение, предобработку."""

    NUM_COLS = ["rooms", "area", "floor", "floors", "year", "dist_center"]
    CAT_COLS = ["district", "furniture"]
    TARGET = "price"

    def __init__(self, path, test_size=0.25, random_state=42):
        self.path = path
        self.test_size = test_size
        self.random_state = random_state
        self.df = None

    def load(self):
        self.df = pd.read_csv(self.path, parse_dates=["date"])
        return self.df

    def split(self):
        if self.df is None:
            self.load()
        X = self.df[self.NUM_COLS + self.CAT_COLS]
        y = self.df[self.TARGET]
        return train_test_split(X, y, test_size=self.test_size,
                                random_state=self.random_state)

    def preprocessor(self, scale=True):
        num_steps = [SimpleImputer(strategy="median")]
        if scale:
            num_steps.append(StandardScaler())
        num = make_pipeline(*num_steps)
        cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore"))
        return make_column_transformer((num, self.NUM_COLS),
                                       (cat, self.CAT_COLS))
