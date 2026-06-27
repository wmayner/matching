# utils/dataframe.py

import functools
from typing import Iterable

import numpy as np
import pandas as pd


def select(df, **kwargs):
    idx = np.ones(df.shape[0], dtype=bool)
    for col, value in kwargs.items():
        if not isinstance(value, str) and isinstance(value, Iterable):
            idx &= df[col].isin(value)
        else:
            idx &= df[col] == value
    return df.loc[idx]


def merge_all(dfs, **kwargs):
    return functools.reduce(lambda left, right: pd.merge(left, right, **kwargs), dfs)


def product_df(dct):
    index = pd.MultiIndex.from_product(dct.values(), names=dct.keys())
    return pd.DataFrame(index=index).reset_index()


def normalize_value(value):
    """Coerce a length-one Series into a raw value."""
    if isinstance(value, pd.Series):
        if (n := len(value)) != 1:
            raise ValueError(f"expected a Series with a single value; got {n}")
        return value.values[0]
    return value
