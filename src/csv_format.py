"""Формат обмена таблицами модели и лабораторного стенда."""

import pandas as pd


def csv_table_bytes(frame: pd.DataFrame, *, decimal: str = ",") -> bytes:
    """Десятичная запятая в сводках, точка в CSV каналов ADS."""
    return frame.to_csv(index=False, sep=";", decimal=decimal, lineterminator="\r\n").encode("utf-8-sig")
