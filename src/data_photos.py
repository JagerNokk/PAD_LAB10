"""Самостоятельное задание: DataModule с шумовым признаком photos."""
from src.data import DataModule


class PhotosDataModule(DataModule):
    """Наследник DataModule: к числовым признакам добавлен photos.

    Исходный класс DataModule не изменяется.
    """

    NUM_COLS = DataModule.NUM_COLS + ["photos"]
