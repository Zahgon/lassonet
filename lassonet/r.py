from dataclasses import asdict

import numpy as np
import torch

from .interfaces import LassoNetClassifier, LassoNetRegressor
from .interfaces import lassonet_path as _lassonet_path


def make_writable(x):
    if isinstance(x, np.ndarray):
        x = x.copy()
    return x


def lassonet_path(X, y, task, *args, **kwargs):
    X = make_writable(X)
    y = make_writable(y)

    def convert_item(item):
        pass

    return list(map(convert_item, _lassonet_path(X, y, task, *args, **kwargs)))


def lassonet_eval(X, task, state_dict, **kwargs):
    pass
