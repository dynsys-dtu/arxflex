"""What each term of a fit contributes to the output."""

import numpy as np

from .compile_model import AR_KEY

CONTRIBUTION_KINDS = ("sample", "gain", "gain_loop")


def contribution(r, term_name, kind="sample"):
    """What a term of the fit r contributes to the output, one value per row
    of the data (as plotted by the regcontribution panels of
    plot_simulation()).

    kind="sample": sum(theta) * term(k), the term's regression input times the
    sum of its coefficients over the lags, in units of the output per sample.
    With the AR coefficients summing to about 1, as for a discretised RC
    model, y(k) - y(k-1) is about sum over the terms of sum(theta) * term, so
    this is the change of the output per sample that the term causes: for a
    heat flow, the heat per sample divided by the heat capacity ("relative
    energy"). It follows the shape of the term, e.g. of the valve curve.
    It is not the lagged sum sum_i theta_i * term(k-i) that enters the one-step
    prediction: when the coefficients of the lags have opposite signs, that sum
    is dominated by the change of the term from one sample to the next.
    term_name "AR" gives (sum of the AR coefficients - 1) * y(k): the part of
    the AR terms that acts as a loss in proportion to the output (zero when the
    coefficients sum to 1). With it, the contributions of all terms sum to
    y(k+1) - y(k) on average, and so to about zero over a long period.

    kind="gain": the same divided by phi(1) = 1 - sum of the AR coefficients,
    i.e. the term times the DC gain of its transfer function: the
    steady-state change of the output the term gives, in units of the output.
    "AR" then gives -y(k), so that again all contributions sum to about zero:
    in steady state y = sum over the terms of gain * term.

    kind="gain_loop": as "gain", but a linear term that is affine in the
    output, c(x) + beta * y such as "Ta - Ti", has its y-part moved to the
    left-hand side of the steady-state equation, which then divides by
    1 - sum(a) - sum over those terms of beta * sum(theta). Such a term
    contributes only gain * c(x), e.g. gain * Ta, with a gain that is a
    fraction of 1 instead of a large number. y inside a nonlinear term (e.g.
    the valve curve) stays where it is. "AR" is again -y(k).

    With the AR coefficients summing to near 1, phi(1) is near zero and the
    "gain" values are large and uncertain."""
    if kind not in CONTRIBUTION_KINDS:
        raise ValueError(f"contribution must be one of {CONTRIBUTION_KINDS}, not {kind!r}")
    y = np.asarray(r["y_data"], float)
    a_sum = float(np.sum(r["theta"][r["theta_of"][AR_KEY]])) if r["Nd"] else 0.0
    if term_name == AR_KEY:
        c = (a_sum - 1.0) * y
        return c if kind == "sample" else -y
    theta_sum = float(np.sum(r["theta"][r["theta_of"][term_name]]))
    if kind == "sample":
        return theta_sum * reg_column(r, term_name)
    if kind == "gain":
        return theta_sum * reg_column(r, term_name) / (1.0 - a_sum)
    affine = affine_in_output(r)
    denominator = 1.0 - a_sum - sum(
        beta * float(np.sum(r["theta"][r["theta_of"][nm]]))
        for nm, (_, beta) in affine.items())
    x = affine[term_name][0] if term_name in affine else reg_column(r, term_name)
    return theta_sum * x / denominator


def affine_in_output(r):
    """{term name: (c, beta)} for the linear terms that are c(x) + beta * y,
    with c a column and beta a number, e.g. "Ta - Ti" with y = Ti gives
    (Ta, -1). Found by evaluating the term with y set to 0, 1 and 2."""
    cm, y = r["compiled"], r["y"]
    out = {}
    for term in cm.terms:
        if term.block is not None or not term.uses_y:
            continue
        cols = [np.asarray(term.bind({**cm.columns, y: np.full(cm.n, v)}).column(), float)
                for v in (0.0, 1.0, 2.0)]
        d1, d2 = cols[1] - cols[0], cols[2] - cols[1]
        ok = np.isfinite(d1) & np.isfinite(d2)
        if not ok.any():
            continue
        beta = float(np.median(d1[ok]))
        if np.allclose(d1[ok], beta) and np.allclose(d2[ok], beta):
            out[term.name] = (cols[0], beta)
    return out


def reg_column(r, term_name):
    """The term's column in the design matrix, before lagging and theta: the
    formula evaluated at the fitted nonlinear parameters."""
    cm = r["compiled"]
    for term, sl in zip(cm.terms, cm.slices):
        if term.name == term_name:
            return np.asarray(term.column(r["params"][sl]), float)
    raise KeyError(term_name)
