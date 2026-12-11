# %% [markdown]
# ---
# title: "arxflex: specifying and analysing a model"
# format:
#   html:
#     toc: true
#     embed-resources: true
#     fig-format: png
#     include-in-header: vignette_header.html
# jupyter: python3
# execute:
#   cache: true
# ---
#
# [Part 1: introduction](vignette.html) · **Part 2: specifying and analysing a model** · [Part 3: all rooms and the heat load](vignette_rooms.html)
#
# This part goes through a model term by term, fits it to room C0.06,
# analyses the fit, and compares it with other model structures.

# %% [markdown]
# The setup is the same as in [part 1](vignette.html): the packages, the
# data, and room C0.06 as a data frame, with the outlier on 17 March removed.

# %%
#| echo: false
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.close("all")
plt.ion()

from arxflex import (fitmodel, print_fit, fit_row, contribution, plot_simulation,
                     plot_residuals, plot_acf, plot_ccf,
                     plot_blocks, plot_daily_residuals)
from arxflex_borgerskolen import load_processed_data, available_rooms, temperature_column

data = load_processed_data()

TFOR = 60.0          # assumed forward temperature [°C]

def room_frame(data, room):
    """The columns one room's models use, with short names."""
    time = data["time"]
    return pd.DataFrame({
        "time": time,
        "one": 1.0,
        "Ti": data[temperature_column(data, room)].to_numpy(float),
        "Ta": data["Ta"].to_numpy(float),
        "Ps": data["Ps"].to_numpy(float),
        "Tset": data["Tset_C" + room].to_numpy(float),
        "Tfor": TFOR,
        "timeofday": (time.dt.hour + time.dt.minute / 60).to_numpy(float),
    })

room = "0.06"
df = room_frame(data, room)
df.loc[df["time"].between("2021-03-17 07:30", "2021-03-17 08:00"), "Ti"] = np.nan


# %% [markdown]
# ## Explaining the details of specifying a model
# A more detailed step through of specifying a model is presented in the following.
# 
# A model is a dict of formula terms:
#
# - `"AR": 2` uses two lags of the output, Ti(k-1) and Ti(k-2).
# - `"Ambient": "Ta - Ti"` is the heat loss to the outside, linear in the data.
# - `"Solar": "s(timeofday, k=5) * Ps"` is the solar radiation multiplied by
#   a **B-spline over the time of day**. The spline describes how much of
#   the radiation reaches the room at each hour (window orientation, shading).
#   `k` is the number of knots.
# - `"Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)"` is the radiator. A
#   **sigmoid valve curve** in the distance to the set-point gives the valve
#   opening, which multiplies the temperature difference that drives the heat
#   flow.
#
# Each term gets one regression coefficient per lag, found by least squares. The
# parameters inside `s()` and `v()` are nonlinear, and SLSQP optimises them.
# For every trial value the regression coefficients are solved again.

# %%
model_sigmoid = {
    "AR": 2,
    "Intercept": "one",
    "Ambient": "Ta - Ti",
    "Solar": "s(timeofday, k=7, knots='free') * Ps",
    "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
}

# %% [markdown]
# ### Fitting
#
# `fitmodel(data, y, model)` returns a dict with everything about the fit.
# `print_fit()` prints a summary: the optimiser result, the hyperparameters
# (the nonlinear parameters), the regression coefficients with their standard
# errors, and the one-step and simulation errors.

# %%
fit_sigmoid = fitmodel(df, "Ti", model_sigmoid)
print_fit(fit_sigmoid)

# %% [markdown]
# Some of the entries in the result:

# %%
print("nonlinear parameters per term:", {k: np.round(v, 3) for k, v in fit_sigmoid["params_of"].items()})
print("one-step RMSE:  ", round(fit_sigmoid["rmse"], 4))
print("simulation RMSE:", round(fit_sigmoid["rmse_sim"], 4))


# %% [markdown]
# ### Analysing the fit
# %%
plot_blocks(fit_sigmoid);

# %% [markdown]
# #### Simulation
#
# The one-step prediction always starts from the measured temperature, so it
# looks good almost regardless of the model. A much stricter test is a
# **simulation**, where the model runs from the inputs only and feeds its own
# output back. `fitmodel()` does this by default and stores it in
# `fit["sim"]`.
#
# `plot_simulation()` draws the measured and simulated output. Panels can be added
# below it: raw inputs (`inputs=`), and by default one panel per term with
# what it contributes to the change of the room temperature per sample
# (`regcontribution=`), in °C per 30 min: the term's input times the sum of
# its coefficients, so a heat flow relative to the heat capacity of the room.
# The last panel, `AR`, is the loss hidden in the AR part,
# (sum of the AR coefficients - 1) * Ti. Together the panels sum to about zero
# over the period: the heat that comes in also goes out.

# %%
plot_simulation(fit_sigmoid, name=f"C{room} sigmoid", top=["Tset"],
                inputs=["Ta", "Ps"]);

# %% [markdown]
# ### Residuals
#
# The one-step residuals should look like white noise. Autocorrelation left
# at small lags means there is dynamics the model does not capture.

# %%
plot_acf(fit_sigmoid, name=f"C{room} sigmoid");

# %% [markdown]
# `plot_residuals()` draws the residuals as a time series, with the one-step
# prediction and the observations below them, and then the same panels as
# `plot_simulation()`, so large residuals can be matched with what the inputs
# and terms did at that time. Zoom in on a period with `xlim=`, e.g.
# `xlim=["2021-03-10", "2021-03-13"]`.

# %%
plot_residuals(fit_sigmoid, name=f"C{room} sigmoid", top=["Tset"],
               inputs=["Ta", "Ps"],
               regcontribution=[["Ambient", "Solar", "Heating"]]);

# %% [markdown]
# ## The estimated nonlinear functions
#
# `plot_blocks()` draws each `s()` and `v()` at the fitted parameters, with
# the knots marked. For the solar term this is the gain over the day. For the
# heating term it is the valve opening against `Tset - Ti`.
#
# Per default the sunniest day (the largest daily sum of `Ps`): the
# function multiplied by `Ps` and by the term's estimated coefficient (summed
# over the lags), in °C.

# %%
plot_blocks(fit_sigmoid);

# %% [markdown]
# The fitted functions are also available as callables, so they can be
# evaluated directly:
# %%
valve = fit_sigmoid["functions"]["Heating"]
print("valve opening at Tset - Ti = -1, 0, 1:", np.round(valve([-1.0, 0.0, 1.0]), 3))

# %% [markdown]
# ## Other model structures
#
# Changing the model is a matter of changing a formula. Here are three
# alternatives to the sigmoid model:
#
# - **free knots:** the solar spline also estimates where its interior knots
#   are, with `knots="free"`.
# - **PCHIP valve:** a monotone spline replaces the sigmoid valve, which
#   allows a more flexible shape (`v(pchip, ..., n=5)`).
# - **no solar:** the solar term is left out, to see how much it explains.

# %%
models = {
    "free knots": {
        "AR": 2,
        "Intercept": "one",
        "Ambient": "Ta - Ti",
        "Solar": "s(timeofday, k=7, knots='free') * Ps",
        "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
    },
    "pchip valve": {
        "AR": 2,
        "Intercept": "one",
        "Ambient": "Ta - Ti",
        "Solar": "s(timeofday, k=7, knots='free') * Ps",
        "Heating": "v(pchip, Tset - Ti, n=5) * (Tfor - Ti)",
    },
}

fits = {"sigmoid": fit_sigmoid}
for label, model in models.items():
    if label not in fits:
        fits[label] = fitmodel(df, "Ti", model)
        plot_blocks(fits[label]);


# %% [markdown]
# `fit_row()` turns a fit into one row of a comparison table. `S` is the
# residual sum of squares of the one-step fit, and `rmse` is the simulation
# RMSE.

# %%
summary = pd.DataFrame([fit_row(f, label) for label, f in fits.items()]).set_index("model")
summary[["n_nonlinear", "success", "S", "sigma", "rmse_onestep", "rmse"]].round(4)

# %%
fig, ax = plt.subplots(figsize=(10, 3.5))
t = df["time"]
ax.plot(t, df["Ti"], color="black", lw=1, label="measured")
for label, f in fits.items():
    ax.plot(t, f["sim"], lw=1, label=f"{label} ({f['rmse_sim']:.3f})")
ax.set_xlabel("Time")
ax.set_ylabel("Ti [°C]")
ax.legend(ncol=3, fontsize=9)
ax.grid(alpha=0.4)
ax.set_title(f"Room C{room}: simulations (RMSE in brackets)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Comparing the valve curves
#
# The fitted valve functions are callables, so the two curves can be drawn
# together. (`plot_blocks(..., xlim=(-4, 4))` gives the
# same x-range in separate figures.)

# %%
fig, ax = plt.subplots(figsize=(5, 3.6))
x = np.linspace(-10, 10, 300)
for label in ("sigmoid", "pchip valve"):
    ax.plot(x, fits[label]["functions"]["Heating"](x), label=label)
ax.set_xlabel("Tset - Ti [°C]")
ax.set_ylabel("valve opening")
ax.legend()
ax.grid(alpha=0.4)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Validation on unseen data
#
# With `n_train` the nonlinear parameters are fitted on the first `n_train`
# samples only. With `refit_on_all_data=False` the regression coefficients are
# fitted on them too, so the rest of the period is a clean test set.
# `rmse_train` and `rmse_test` give the simulation error on each part.

# %%
n_train = int(20 * fit_sigmoid["per_day"])   # the first 20 days
fit_val = fitmodel(df, "Ti", model_sigmoid, n_train=n_train, refit_on_all_data=False)
print(f"simulation RMSE: training {fit_val['rmse_train']:.3f}, test {fit_val['rmse_test']:.3f}")
plot_simulation(fit_val, name=f"C{room} sigmoid, validation", top=["Tset"]);
plt.show()
# %% [markdown]
# ## Using your own data and extending blocks
#
# Nothing above is specific to Borgerskolen except `room_frame()`. For your
# own data:
#
# 1. Make a data frame with one column per variable, using the names you want
#    in the formulas.
# 2. Write the model as a dict of formulas. `s(x, ...)` gives a B-spline in
#    any variable, `v(sigmoid, x)` a sigmoid, `v(pchip, x, n=...)` a monotone
#    spline. A term may contain at most one of these, multiplied or divided
#    by data expressions.
# 3. Call `fitmodel(df, "y", model)` and look at the result with `print_fit`
#    and the `plot_*` functions.
#
# The options of each block are documented in its docstring, e.g.
# `help(arxflex.BSplineBlock)` and `help(arxflex.PchipBlock)`. New blocks can
# be added with `arxflex.register_block()`.


# %% [markdown]
# Next: [part 3, all rooms and the heat load](vignette_rooms.html).
