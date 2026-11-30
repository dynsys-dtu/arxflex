"""Measured and simulated output of a fit, with inputs and terms below."""

from .plot_helpers import TimeAxis, data_column, stacked_figure

TOP_COLOURS = ("grey", "purple", "teal")


def plot_simulation(r, name="model", inputs=(), reginput=(), regcontribution="all",
                    data=None, per_day=None, time=None, xlim=None, top=(),
                    contribution="sample"):
    """Measured and simulated output, with panels of inputs and terms below.

    r       : the result dict from fitmodel()
    name    : name used in the title
    inputs  : one panel per entry, e.g. ["Ta", ["Ta", "Ti"]] draws Ta alone and
              then Ta and Ti together in one panel on a shared y-axis, so their
              levels can be compared; taken from `data`, or from the columns the
              model already read
    reginput: term names, e.g. "heating", ["solar", "heating"] for two panels,
              or [["solar", "heating"]] for both in one panel; plots the column
              that term contributes to the design matrix, i.e. the formula
              evaluated at the fitted nonlinear parameters, which is how the
              nonlinear function actually enters the regression; "all" gives
              one panel per term of the model. Names the model doesn't have are
              ignored, so the same list can be used for models with different
              terms
    regcontribution: term names, given as for `reginput`; plots the term's
              regression input times the sum of its coefficients over the
              lags, sum(theta) * term(k): the change of the output per sample
              that the term causes, e.g. for a heat flow the heat per sample
              divided by the heat capacity ("relative energy"), in units of the
              output per sample. "AR" adds (sum of the AR coefficients - 1) * y,
              the loss hidden in the AR part; with it, all contributions sum to
              about zero over a long period (to the change of y per sample on
              average). Default "all": one panel per term, then "AR"; () for none.
              Names the model doesn't have are ignored, so the same list can be
              used for models with different terms
    data    : the data frame, needed only for `inputs` that no formula uses, or
              when `time` is a column name
    per_day : samples per day; given, the time axis is in days counted from
              the first sample instead of dates
    time    : time stamps of the samples, one per row of the data the model was
              fitted to, or the name of that column in `data`; the time axis
              shows them as dates. By default the time stamps of the fit, when
              the data had a time column (see fitmodel); without them, and
              without `per_day`, the axis is in sample numbers
    xlim    : (lo, hi) range of the time axis. With dates, give time stamps,
              e.g. ["2021-03-01 10:00", "2021-03-01 12:00"]; a string without a
              time zone is read in the time zone of the time stamps. Otherwise
              give days (with `per_day`) or sample numbers. The y-axes are scaled to
              the data inside the range.
    top     : columns drawn in the upper panel with the measured and simulated
              output, on the same axis, e.g. ["Tset"] for the set-point; taken
              from `data`, or from the columns the model already read
    contribution: what the `regcontribution` panels show. "sample" (default):
              sum(theta) * term(k), the change of the output per sample, as
              above. "gain": the term times the DC gain of its transfer
              function, sum(theta) / (1 - sum of the AR coefficients): the
              steady-state change of the output the term gives, in units of
              the output; "AR" is then -y, so all panels again sum to about
              zero. With the AR coefficients summing to near 1 the gains are
              large and uncertain. "gain_loop": as "gain", but a linear term
              that is affine in the output, such as "Ta - Ti", has its output
              part moved to the left-hand side, i.e. into the denominator
              1 - sum(a) - beta * sum(theta) (beta = -1 for "Ta - Ti"); its
              panel then shows only gain * Ta, and the gains are smaller and
              better determined. The output inside a nonlinear term stays.

    Returns the matplotlib figure.
    """
    y, sim = r["y_data"], r["sim"]

    def draw(ax, t):
        ax.plot(t, y, color="orangered", lw=1, label=f"{r['y']} measured")
        if sim is not None:
            ax.plot(t, sim, color="deepskyblue", lw=1.5, label="simulation")
        for j, col in enumerate([top] if isinstance(top, str) else top):
            ax.plot(t, data_column(r, col, data), color=TOP_COLOURS[j % len(TOP_COLOURS)],
                    lw=1, label=col, zorder=1)          # behind the output
        ax.set_ylabel(r["y"])

    title = f"{name}: {r['y']}, Nd = {r['Nd']}"
    if sim is not None:
        title += f", simulation RMSE {r['rmse_sim']:.3f}"
    axis = TimeAxis(r, per_day, time, data, xlim)
    return stacked_figure(r, draw, title, axis, inputs, reginput,
                          regcontribution, data, contribution)
