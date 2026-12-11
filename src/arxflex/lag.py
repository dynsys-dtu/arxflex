"""Lag a series by any real number of samples."""

import math

import numpy as np


def lag(x, d):
    """x lagged by d samples, where d may be any real number.

    With n = floor(d) and f = d - n, the result is

        x_lag(t) = (1 - f) * x(t - n) + f * x(t - n - 1)

    a linear interpolation between the two nearest whole lags. E.g. d = 0.2
    gives 0.8 * x(t) + 0.2 * x(t - 1), d = 1 gives x(t - 1), and a negative d
    leads: d = -0.2 gives 0.8 * x(t) + 0.2 * x(t + 1).

    x : a 1-d or 2-d array, lagged along the first axis (rows are time), or a
        pandas Series or DataFrame, which keeps its index and column names.
    The first ceil(d) values are NaN, as there is no data to lag from; for a
    negative d the last ceil(-d).
    """
    d = float(d)
    if not math.isfinite(d):
        raise ValueError(f"the lag must be a finite number, not {d}")
    n = math.floor(d)
    f = d - n
    if hasattr(x, "shift"):                 # pandas: keeps the index and the names
        x = x.astype(float)
        return (1.0 - f) * x.shift(n) + f * x.shift(n + 1) if f else x.shift(n)
    x = np.asarray(x, float)
    out = _shift(x, n)
    return (1.0 - f) * out + f * _shift(x, n + 1) if f else out


def _shift(x, n):
    """x moved n rows down (up for a negative n), with NaN in the rows left empty."""
    out = np.full_like(x, np.nan)
    if n == 0:
        out[...] = x
    elif 0 < n < len(x):
        out[n:] = x[:-n]
    elif -len(x) < n < 0:
        out[:n] = x[-n:]
    return out
