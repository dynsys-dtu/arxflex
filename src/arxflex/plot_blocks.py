"""The nonlinear functions of a fit, one figure each."""

import ast

import numpy as np

from .nonlinear_blocks import BSplineBlock, PchipBlock, SigmoidBlock
from .plot_helpers import _time_stamps


def plot_blocks(r, show_knots=True, xlim=None, sigmoid_range=(0.02, 0.98),
                sim_range=True, max_day="auto", per_day=None, time=None, data=None,
                max_day_layout="side", max_by="day"):
    """One figure per nonlinear function (s() or v()) of the model, drawn
    against its input at the fitted parameters.

    r          : the result dict from fitmodel()
    show_knots : mark the spline knots
    xlim       : (lo, hi) x-axis range of all figures, so they can be compared
                 (None: the range of each block's input). A B-spline is only
                 defined on its domain and is always drawn there.
    sigmoid_range : (lo, hi) values of a sigmoid between which it is drawn,
                 e.g. from 0.02 to 0.98, so the whole rise is shown whatever
                 its slope (None: the range of the input; `xlim` overrides it)
    sim_range  : shade the range of the input in the simulation, for v()
                 functions whose input depends on the output, e.g. Tset - Ti
                 with the simulated Ti (the simulation recomputes it at every
                 step); the x-axis is widened where the range reaches beyond it
    max_day    : term names, e.g. ["solar"], whose figure gets a second panel
                 with the largest that the term adds to the output, drawn
                 against the function's input as sum(theta) * f(x) * Ps, in
                 the units of the output, for "s(timeofday) * Ps" with Ps the
                 data the function multiplies. Which Ps is set by `max_by`.
                 The first panel also shows that Ps, on a right-hand axis.
                 Terms the model doesn't have are skipped, so one list can be
                 used for several models. "auto" (default): every s() term
                 multiplied by a data column, e.g. "s(timeofday) * Ps" (when
                 the days can be found, for max_by="day"); () for none.
    max_by     : "day" (default): Ps of the day with the largest daily sum
                 of Ps (the sunniest day).
                 "slot": for each value of the function's input, e.g. each
                 time of day, the largest Ps at that value over the whole
                 period (a clear-sky envelope).
    per_day, time, data : how samples are grouped into days for
                 max_by="day": calendar days of the time stamps `time` (or of
                 the column `time` of `data`), or else blocks of `per_day`
                 samples counted from the first sample; by default the time
                 stamps of the fit (when the data had a time column)
    max_day_layout : "side" (default) draws the two panels of a `max_day`
                 figure side by side, "stacked" one above the other

    Returns {term name: matplotlib figure}.
    """
    import matplotlib.pyplot as plt

    if max_day_layout not in ("side", "stacked"):
        raise ValueError(f"max_day_layout must be 'side' or 'stacked', not {max_day_layout!r}")
    if max_by not in ("slot", "day"):
        raise ValueError(f"max_by must be 'slot' or 'day', not {max_by!r}")
    cm = r["compiled"]
    if per_day is None and time is None:
        time = r.get("time")                    # from the time column of the data
    auto = isinstance(max_day, str) and max_day == "auto"
    if auto:
        found_days = per_day is not None or time is not None or max_by == "slot"
        max_day = [t.name for t in cm.terms
                   if isinstance(t.block, BSplineBlock) and np.ndim(t.const) > 0
                   and found_days]
    max_day = [max_day] if isinstance(max_day, str) else list(max_day)
    max_day = [nm for nm in max_day
               if any(t.name == nm and t.block is not None for t in cm.terms)]
    days = (_days(len(r["y_data"]), per_day, time, data)
            if max_day and max_by == "day" else None)

    figures = {}
    for term, sl in zip(cm.terms, cm.slices):
        if term.block is None:
            continue
        block, p = term.block, r["params"][sl]
        # nanmin/nanmax: with a missing sample in the input, min/max give NaN
        # and the curve disappears, leaving only the knots
        lo, hi = float(np.nanmin(block.x)), float(np.nanmax(block.x))
        if isinstance(block, BSplineBlock):
            lo, hi = block.lo, block.hi
        elif isinstance(block, PchipBlock):
            # cover all knots, also those outside the range of the data
            lo, hi = min(lo, block.lower), max(hi, block.upper)
        elif isinstance(block, SigmoidBlock) and sigmoid_range is not None:
            # 1/(1+exp(-alpha*(x+offset))) = q at x = -offset + logit(q)/alpha
            alpha, offset = p
            ends = [-offset + np.log(q / (1 - q)) / alpha for q in sigmoid_range]
            lo, hi = min(ends), max(ends)
        span = (_sim_input_range(r, term)
                if sim_range and not isinstance(block, BSplineBlock) else None)
        if span is not None:
            lo, hi = min(lo, span[0]), max(hi, span[1])
        if xlim is not None and not isinstance(block, BSplineBlock):
            lo, hi = xlim
        xx = np.linspace(lo, hi, 300)

        if term.name in max_day:
            if max_day_layout == "side":
                fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)
            else:
                fig, (ax, ax2) = plt.subplots(2, 1, figsize=(4.5, 5.6), sharex=True)
            axes = (ax, ax2)
        else:
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            axes = (ax,)
        ax.plot(xx, r["functions"][term.name](xx), color="black")
        if show_knots and isinstance(block, PchipBlock):
            ax.scatter(*block.knots_and_values(p), color="firebrick", s=18, zorder=3)
        elif show_knots and isinstance(block, BSplineBlock):
            for k in block.knots(p):
                for a in axes:
                    a.axvline(k, color="firebrick", ls=":", lw=1)
        ax.set_ylabel(f"{block.kind}({block.name})")
        ax.set_title(term.text, fontsize=9)
        if span is not None:
            ax.axvspan(*span, color="steelblue", alpha=0.12, lw=0,
                       label=f"input in the simulation: {span[0]:.2f} to {span[1]:.2f}")
            ax.legend(fontsize=8, loc="upper left")
        if term.name in max_day:
            if max_by == "day":
                _draw_max_day(ax, ax2, r, term, block, p, days)
            else:
                _draw_max_slot(ax, ax2, r, term, block, p)
        for a in (axes if max_day_layout == "side" else axes[-1:]):
            a.set_xlabel(f"input of {block.kind}() in term {term.name!r}")
        if xlim is not None:
            ax.set_xlim(xlim)
        for a in axes:
            a.grid(alpha=0.4, ls="--")
        fig.tight_layout()
        figures[term.name] = fig
    return figures


def _sim_input_range(r, term):
    """(min, max) of the block's input with the simulated output in place of
    the measured one, as simulate_model() computes it; None when the input
    does not depend on the output or there is no simulation."""
    cm = r["compiled"]
    if r["sim"] is None or not term.uses_y:
        return None
    env = {v: cm.columns[v] for v in term.variables if v != cm.y_name}
    env[cm.y_name] = np.asarray(r["sim"], float)
    x_sim = np.asarray(term.bind(env).block.x, float)
    if np.allclose(x_sim, term.block.x, equal_nan=True):
        return None                          # the output is not in the input
    return float(np.nanmin(x_sim)), float(np.nanmax(x_sim))


def _days(n, per_day, time, data):
    """(day of each sample, label of a day): calendar days of the time
    stamps, or blocks of per_day samples."""
    if time is not None:
        t = _time_stamps(data[time] if isinstance(time, str) else time)
        if len(t) != n:
            raise ValueError(f"time has {len(t)} values, but the data has {n} rows")
        day = np.asarray(t.date) if hasattr(t, "date") else t.astype("datetime64[D]")
        return day, str
    if per_day:
        return np.arange(n) // int(round(per_day)), lambda d: f"day {d + 1}"
    raise ValueError("max_day needs per_day or time to find the days "
                     "(or data with a time column in fitmodel)")


def _draw_max_day(ax_top, ax, r, term, block, p, days):
    """On the day with the largest daily sum of the multiplier: the multiplier
    on a right-hand axis of ax_top, and sum(theta) * f(x) * multiplier in ax,
    per sample against x."""
    if term.const is None or np.ndim(term.const) == 0:
        raise ValueError(f"max_day: the function in term {term.name!r} is not "
                         "multiplied by a data column")
    day, label = days
    mult = np.asarray(term.const, float)
    keys = np.unique(day)
    sums = [np.nansum(mult[day == k]) for k in keys]
    best = keys[int(np.argmax(sums))]
    on = day == best
    theta = float(np.sum(r["theta"][r["theta_of"][term.name]]))
    x = np.asarray(block.x, float)[on]
    y = theta * np.asarray(block.evaluate(p), float)[on] * mult[on]
    order = np.argsort(x)
    name = _multiplier_text(term.text)

    right = ax_top.twinx()
    right.plot(x[order], mult[on][order], color="goldenrod", lw=1.2)
    right.set_ylabel(f"{name} on {label(best)}", color="goldenrod")
    right.tick_params(axis="y", colors="goldenrod")

    ax.plot(x[order], y[order], color="seagreen", marker="o", ms=2.5, lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel(f"{r['y']} contribution")
    ax.set_title(f"× {name} × Σθ on {label(best)}, the day with the largest "
                 f"sum of {name}", fontsize=9)


def _draw_max_slot(ax_top, ax, r, term, block, p):
    """For each value of the function's input x (e.g. each time of day), the
    largest multiplier at that x over the whole period: that envelope on a
    right-hand axis of ax_top, and sum(theta) * f(x) * envelope in ax."""
    if term.const is None or np.ndim(term.const) == 0:
        raise ValueError(f"max_day: the function in term {term.name!r} is not "
                         "multiplied by a data column")
    x_all = np.asarray(block.x, float)
    mult = np.asarray(term.const, float)
    ok = np.isfinite(x_all) & np.isfinite(mult)
    # x rounded so that e.g. 7.4999999 and 7.5 fall in the same slot
    x, inverse = np.unique(np.round(x_all[ok], 6), return_inverse=True)
    if len(x) > ok.sum() / 2:
        raise ValueError(f"max_day: the input of the function in term {term.name!r} "
                         f"has {len(x)} different values in {ok.sum()} samples, "
                         "too many to take a maximum per value; use max_by='day'")
    env = np.full(len(x), -np.inf)
    np.maximum.at(env, inverse, mult[ok])
    theta = float(np.sum(r["theta"][r["theta_of"][term.name]]))
    f = np.asarray(r["functions"][term.name](x), float)
    name = _multiplier_text(term.text)

    right = ax_top.twinx()
    right.plot(x, env, color="goldenrod", lw=1.2)
    right.set_ylabel(f"max {name} per input value", color="goldenrod")
    right.tick_params(axis="y", colors="goldenrod")

    ax.plot(x, theta * f * env, color="seagreen", marker="o", ms=2.5, lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel(f"{r['y']} contribution")
    ax.set_title(f"× max {name} per input value × Σθ, over the whole period",
                 fontsize=9)


def _multiplier_text(text):
    """The data part of "f(...) * data" as written in the formula, e.g. "Ps"
    in "s(timeofday, k=5) * Ps"; "data" when the formula has another form."""
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return "data"

    def has_block(n):
        return any(isinstance(c, ast.Call) and getattr(c.func, "id", None) in ("s", "v")
                   for c in ast.walk(n))

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if has_block(node.left) and not has_block(node.right):
            return ast.unparse(node.right)
        if has_block(node.right) and not has_block(node.left):
            return ast.unparse(node.left)
    return "data"
