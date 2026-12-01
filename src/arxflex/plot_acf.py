"""Autocorrelation of the one-step residuals of a fit."""

import numpy as np


def plot_acf(r, name="model", maxlag=40):
    """Autocorrelation of the one-step residuals, with the 95% band
    ±1.96/√N for white noise as R's acf() draws it (N residuals;
    qnorm(0.975) = 1.959964): residuals that are white stay inside it at about
    19 of 20 lags.

    Missing residuals (NaN, e.g. where the data has a gap) are skipped: each
    lag uses the pairs of residuals where both are there.

    r      : the result dict from fitmodel()
    name   : name used in the title
    maxlag : largest lag, in samples

    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    resid = np.asarray(r["resid"], float)
    maxlag = min(maxlag, len(resid) - 1)
    lags = np.arange(maxlag + 1)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.vlines(lags, 0, _acf(resid, lags), lw=1)
    ax.axhline(0, color="black", lw=0.6)
    bound = 1.959964 / np.sqrt(int(np.isfinite(resid).sum()))
    for b in (bound, -bound):
        ax.axhline(b, color="blue", ls="--", lw=0.8)
    ax.set_xlim(-0.5, maxlag + 0.5)          # lag 0 (always 1) is shown too
    ax.set_xlabel("lag")
    ax.set_ylabel("autocorrelation")
    ax.grid(alpha=0.4)
    ax.set_title(f"{name}: ACF of the one-step residuals (dashed: ±1.96/√N)", fontsize=10)
    fig.tight_layout()
    return fig


def _acf(e, lags):
    """corr(e(k), e(k - lag)) for each lag, over the pairs where both are
    finite, as R's acf(na.action = na.pass): e is centred and scaled with
    all its finite values, and each lag's sum of products is divided by the
    number of finite values."""
    ok = np.isfinite(e)
    e = np.where(ok, e - e[ok].mean(), 0.0)    # missing values add nothing
    c0 = e @ e
    return np.array([e[lag:] @ e[:len(e) - lag] for lag in lags]) / c0
