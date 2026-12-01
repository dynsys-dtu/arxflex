"""Helpers shared by the plot functions: the time axis, the panels of inputs
and regression terms, and the stacked figure of plot_simulation() and
plot_residuals()."""

import numpy as np

from .compile_model import AR_KEY
from .contribution import (CONTRIBUTION_KINDS, affine_in_output, contribution,
                           reg_column)

# Series colours within one panel; all series of a panel share one y-axis.
INPUT_COLOURS = ("steelblue", "goldenrod", "purple", "teal")
REG_COLOURS = ("seagreen", "firebrick", "purple", "goldenrod")


def as_panels(spec):
    """"a" or ["a", ["b", "c"]] -> [["a"]] / [["a"], ["b", "c"]]: one entry per
    panel, each holding the names drawn in it."""
    spec = [spec] if isinstance(spec, str) else list(spec)
    return [[p] if isinstance(p, str) else list(p) for p in spec]


def term_panels(r, spec, arg, with_ar=False, ignore_unknown=False):
    """Panels of term names, as as_panels(); "all" gives one panel per term.
    with_ar: "AR" is allowed too, and "all" ends with it (when the model has
    output lags). ignore_unknown: names the model doesn't have are left out
    (and panels left empty are dropped) instead of raising an error, so one
    list can be used for models with different terms. `arg` is the argument
    name, for the error message."""
    names = [t.name for t in r["compiled"].terms]
    if with_ar and r["Nd"]:
        names.append(AR_KEY)
    panels = [[nm] for nm in names] if spec == "all" else as_panels(spec)
    if ignore_unknown:
        panels = [[t for t in panel if t in names] for panel in panels]
        return [panel for panel in panels if panel]
    unknown = [t for panel in panels for t in panel if t not in names]
    if unknown:
        raise ValueError(f"unknown term(s) {unknown} in {arg}; the model has {names}")
    return panels


def term_text(r, term_name, kind="sample"):
    if term_name == AR_KEY:
        return f"(sum of AR coefficients - 1) * {r['y']}" if kind == "sample" else f"-{r['y']}"
    if kind == "gain_loop" and term_name in affine_in_output(r):
        text = next(t.text for t in r["compiled"].terms if t.name == term_name)
        return f"{text}, without the {r['y']} part"
    return next(t.text for t in r["compiled"].terms if t.name == term_name)


def data_column(r, col, data):
    """An input column: from `data`, or from the columns the model read."""
    if data is not None and col in data:
        return np.asarray(data[col], float)
    if col in r["compiled"].columns:
        return r["compiled"].columns[col]
    raise KeyError(f"{col!r} is not a column of the model; pass data=...")


class TimeAxis:
    """The time axis of a fit: samples, days (per_day) or time stamps (time;
    by default those of the fit, when the data had a time column).

    t       : x values, one per row of the data
    label   : x-axis label
    xlim    : the range to show, converted to the units of t (or None)
    t_train : where the training period ends, on the axis (or None)
    """

    def __init__(self, r, per_day=None, time=None, data=None, xlim=None):
        n = len(r["y_data"])
        if per_day is None and time is None:
            time = r.get("time")                # from the time column of the data
        self.dates = time is not None
        if self.dates:
            t = _time_stamps(data[time] if isinstance(time, str) else time)
            if len(t) != n:
                raise ValueError(f"time has {len(t)} values, but the data has {n} rows")
            # Within one calendar year the dates are shown without the year,
            # which goes into the axis label instead
            years = sorted({int(y) for y in _years(t)})
            self.one_year = len(years) == 1
            self.label = f"Time ({years[0]})" if self.one_year else "Time"
            if xlim is not None:
                xlim = [_time_stamp(v, t) for v in xlim]
        else:
            t = np.arange(n) / (per_day if per_day else 1)
            self.label = "Time [days]" if per_day else "Sample"
        self.t, self.xlim = t, xlim
        n_train = r["n_train"]
        self.t_train = t[n_train] if n_train and n_train < n else None

    def apply(self, axes):
        """Readable date labels with time stamps, and the range xlim with each
        y-axis scaled to the data inside it."""
        if self.dates:
            import matplotlib.dates as mdates
            loc = mdates.AutoDateLocator()
            # days as YYYY-mm-dd; zoomed in to hours, the date goes to the
            # offset at the end of the axis
            day = "%m-%d" if self.one_year else "%Y-%m-%d"
            month = "%b" if self.one_year else "%Y-%m"
            fmt = mdates.ConciseDateFormatter(
                loc, formats=["%Y", month, day, "%H:%M", "%H:%M", "%S.%f"],
                zero_formats=["", month, day, day, "%H:%M", "%H:%M"],
                offset_formats=["", "", "", day, day, day + " %H:%M"])
            for ax in axes:
                ax.xaxis.set_major_locator(loc)
                ax.xaxis.set_major_formatter(fmt)
        if self.xlim is not None:
            for ax in axes:
                ax.set_xlim(*self.xlim)          # also for axes that don't share x
                _fit_ylim(ax)


def stacked_figure(r, draw_top, title, axis, inputs=(), reginput=(),
                   regcontribution=(), data=None, contribution_kind="sample"):
    """A figure with the top panel drawn by draw_top(ax, t), and one panel per
    entry of `inputs`, `reginput` and `regcontribution` stacked under it.
    contribution_kind: "sample" or "gain", see contribution().
    draw_top may also be a list of such functions, one top panel each."""
    import matplotlib.pyplot as plt

    if contribution_kind not in CONTRIBUTION_KINDS:
        raise ValueError(f"contribution must be one of {CONTRIBUTION_KINDS}, "
                         f"not {contribution_kind!r}")
    inputs = as_panels(inputs)
    reginput = term_panels(r, reginput, "reginput", ignore_unknown=True)
    regcontribution = term_panels(r, regcontribution, "regcontribution",
                                  with_ar=True, ignore_unknown=True)
    t = axis.t

    def draw_panel(ax, series, colours):
        """series: [(ylabel, legend label, values), ...] drawn in one panel.
        All series of a panel share one y-axis, so their levels are directly
        comparable; put quantities of different units in separate panels."""
        for j, (_, lab, vals) in enumerate(series):
            ax.plot(t, vals, color=colours[j % len(colours)], lw=1, label=lab)
        ax.grid(alpha=0.4)
        ax.set_ylabel(" / ".join(nm for nm, _, _ in series))
        if len(series) > 1:
            ax.legend(fontsize=8, loc="upper right", ncol=min(len(series), 3))
        if axis.t_train is not None:
            ax.axvline(axis.t_train, color="grey", ls=":")

    def draw_terms(axes, panels, values, what):
        for ax, panel in zip(axes, panels):
            series = []
            for nm in panel:
                text = term_text(r, nm, contribution_kind)
                series.append((nm if len(panel) > 1 else f"{nm}\n({what})",
                               f"{nm}: {text}" if len(panel) > 1 else text,
                               values(r, nm)))
            draw_panel(ax, series, REG_COLOURS)

    tops = list(draw_top) if isinstance(draw_top, (list, tuple)) else [draw_top]
    ntop = len(tops)
    nrows = ntop + len(inputs) + len(reginput) + len(regcontribution)
    fig, axes = plt.subplots(nrows, 1,
                             figsize=(11, 2.8 + 2.3 * (ntop - 1) + 1.5 * (nrows - ntop)),
                             sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [1.8] * ntop + [1] * (nrows - ntop)})
    axes = axes[:, 0]
    for i, (ax, draw) in enumerate(zip(axes, tops)):
        draw(ax, t)
        if axis.t_train is not None:
            ax.axvline(axis.t_train, color="grey", ls=":",
                       label="end of training" if i == 0 else None)
        ax.legend(ncol=3, fontsize=9)
        ax.grid(alpha=0.4)

    rows = iter(axes[ntop:])
    for panel in inputs:
        draw_panel(next(rows), [(c, c, data_column(r, c, data)) for c in panel],
                   INPUT_COLOURS)
    # The terms as the regression sees them: the formula evaluated at the
    # fitted nonlinear parameters, before lagging and before theta.
    draw_terms([next(rows) for _ in reginput], reginput, reg_column,
               "regression input")
    # The same multiplied by the sum of its coefficients: the change of the
    # output per sample the term causes, or by the DC gain: the steady-state
    # change of the output (see contribution()).
    draw_terms([next(rows) for _ in regcontribution], regcontribution,
               lambda r, nm: contribution(r, nm, contribution_kind),
               "per sample" if contribution_kind == "sample" else "DC gain * input")
    axes[-1].set_xlabel(axis.label)
    axis.apply(axes)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _time_stamps(time):
    """Time stamps as a pandas DatetimeIndex (keeping the time zone), or as
    numpy datetime64 when pandas isn't installed."""
    try:
        import pandas as pd
    except ImportError:
        return np.asarray(time, dtype="datetime64[ns]")
    return pd.DatetimeIndex(time)


def _years(t):
    """The calendar year of each time stamp (pandas or numpy datetime64)."""
    if hasattr(t, "year"):
        return np.asarray(t.year)
    return np.asarray(t, dtype="datetime64[Y]").astype(int) + 1970


def _time_stamp(value, t):
    """One end of xlim as a time stamp comparable with `t`: a string or a
    naive time stamp is taken to be in the time zone of `t`."""
    if not hasattr(t, "tz"):                 # numpy datetime64
        return np.datetime64(value, "ns")
    import pandas as pd
    v = pd.Timestamp(value)
    if t.tz is not None and v.tz is None:
        v = v.tz_localize(t.tz)
    elif t.tz is None and v.tz is not None:
        v = v.tz_convert(None)
    return v


def _fit_ylim(ax, margin=0.05):
    """Scale the y-axis to the plotted data that lies inside the x-range.
    Only lines drawn in data coordinates count, not axvline/axhline."""
    lo, hi = sorted(ax.get_xlim())
    ys = []
    for line in ax.get_lines():
        if line.get_transform() != ax.transData:
            continue
        xy = np.asarray(line.get_xydata(), float)   # x already as numbers
        inside = (xy[:, 0] >= lo) & (xy[:, 0] <= hi) & np.isfinite(xy[:, 1])
        ys.append(xy[inside, 1])
    ys = np.concatenate(ys) if ys else np.zeros(0)
    if ys.size:
        y0, y1 = ys.min(), ys.max()
        pad = (y1 - y0) * margin or abs(y0) * margin or 1.0
        ax.set_ylim(y0 - pad, y1 + pad)
