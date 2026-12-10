# %% [markdown]
# ---
# title: "arxflex: modelling room temperatures in Borgerskolen"
# format:
#   html:
#     toc: true
#     embed-resources: true
#     fig-format: png
#     include-in-header:
#       text: |
#         <style>
#         .cell-output-display img, details img, figure img { max-width: 100%; height: auto; cursor: zoom-in; }
#         /* Printed output: a light box with a coloured bar and a label,
#            indented by about two characters */
#         .cell-output-stdout { margin-left: 2ch; }
#         .cell-output-stdout pre {
#           background: #f4f8fb;
#           border-left: 4px solid #4a90c2;
#           padding: 0.6em 0.9em;
#           font-size: 0.85em;
#         }
#         .cell-output-stdout::before {
#           content: "Output";
#           display: block;
#           font-size: 0.75em;
#           color: #4a90c2;
#           font-weight: 600;
#         }
#         /* Code cells: a green bar and a label */
#         div.cell-code {
#           border-left: 4px solid #3a9a5b;
#           padding-left: 0.5em;
#         }
#         div.cell-code::before {
#           content: "Code";
#           display: block;
#           font-size: 0.75em;
#           color: #3a9a5b;
#           font-weight: 600;
#         }
#         </style>
#         <script>
#         // Click a figure: open it at full resolution in a new tab, to zoom.
#         // The images are embedded as data: URLs, which browsers don't open
#         // as a page, so the new tab gets a blob: URL of the same image.
#         document.addEventListener("click", function (e) {
#           var img = e.target.closest(".cell-output-display img, details img, figure img");
#           if (!img) return;
#           e.preventDefault();
#           var tab = window.open("", "_blank");
#           fetch(img.src).then(function (r) { return r.blob(); })
#             .then(function (b) { tab.location = URL.createObjectURL(b); });
#         });
#         </script>
# jupyter: python3
# execute:
#   cache: true
# ---
#
# This vignette shows how to use **arxflex** to fit ARX models with nonlinear
# input blocks to room temperatures, simulate them, and compare models. It
# uses the example data in **arxflex-borgerskolen**: 30-min measurements from
# a school in March 2021.

# %% [markdown]
# <!--
# You can run it cell by cell (`# %%` marks a cell) in Emacs, VS Code or
# Jupyter, or render it to HTML from `examples/borgerskolen`:
#
# ```sh
# quarto render vignette.py                    # HTML page with the figures
# jupytext --to ipynb --execute vignette.py    # or an executed notebook
# ```
#
# It needs both packages and the optional extras:
#
# ```sh
# pip install ".[pandas,plot]" ./examples/borgerskolen plotly
# ```
# -->

# %% [markdown]
# ## Setup
#
# Two packages are available: `arxflex` holds the modelling
# functions. `arxflex_borgerskolen` holds only the example data and a
# few helpers to find the columns of a room.
#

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

# %% [markdown]
# ## The data
#
# `load_processed_data()` returns one data frame: 1295 samples every 30 min,
# from 1 to 27 March 2021 (UTC). It holds the temperature and thermostat
# set-point of each room, plus the outdoor temperature `Ta` and the global
# radiation `Ps` from the DMI weather station in Sjaelsmark, all in UTC, and
# the building's other channels, e.g. its heat load `Pheat` [kW].

# %%
# The dimensions of the data
data = load_processed_data()
print(data.shape)
# %%
# The time range
print(data["time"].iloc[0])
print(data["time"].iloc[-1])
# %% The available rooms
print(" ".join(available_rooms(data)))


# %% [markdown]
# ### One room as a data frame
#
# | column      | meaning                                              |
# |-------------|------------------------------------------------------|
# | `Ti`        | room temperature [°C], the output                    |
# | `Ta`        | outdoor temperature [°C]                             |
# | `Ps`        | global radiation [kW/m²]                             |
# | `Tset`      | thermostat set-point [°C]                            |
# | `Tfor`      | forward temperature of the heating, assumed 60 °C    |
# | `timeofday` | hour of the day (UTC), for the solar gain spline     |
#
# We do some processing to get the data for a single room into a data frame (df). Seen for one room in the plot below

# %%
#| echo: false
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

# Set the room to model
room = "0.06"
available_rooms(data)
df = room_frame(data, room)


# Make a ts plot
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
axes[0].plot(df["time"], df["Ti"], label="Ti", color="orangered")
axes[0].plot(df["time"], df["Tset"], label="Tset", color="grey", lw=1)
axes[0].set_ylabel("°C")
axes[0].legend()
axes[1].plot(df["time"], df["Ta"], color="steelblue")
axes[1].set_ylabel("Ta [°C]")
axes[2].plot(df["time"], df["Ps"], color="goldenrod")
axes[2].set_ylabel("Ps [kW/m²]")
for ax in axes:
    ax.grid(alpha=0.4)
fig.suptitle(f"Room C{room}")
fig.tight_layout()


# %% [markdown]
# Identify an outlier, which maybe is a door or window opening, creating a sudden drop in room air temperature (this was noticed later in the modelling, so now "fixed" here in the beginning):
# %%
# A sudden drop
df[df["time"].between("2021-03-17 06:30", "2021-03-17 08:30")]


# %% [markdown]
# Temperature immediately returns the step after, so mark it and the one after as missing, e.g. a bad measurement:
# %%
df.loc[df["time"].between("2021-03-17 07:30", "2021-03-17 08:00"), "Ti"] = np.nan
df[df["time"].between("2021-03-17 06:30", "2021-03-17 08:30")]


# %% [markdown]
# ## First, an introduction example with a simple forward selection
# %% [markdown]
# ### Fit a too simple model
# A too simple model: Just one auto-regressive lag, and is not including the ambient and solar parts.
#
# The heating part: v(sigmoid, Tset - Ti) models the heat input using a sigmoid (two hyper parameters: position and slope).

# %%
model = {
    "AR": 1,
    "Intercept": "one",
    "Ambient": "Ta - Ti",
    "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
}
# Fit it to the data 
fit = fitmodel(df, "Ti", model)

# %% [markdown]
# Check the RMSEs:
# %%
print_fit(fit, "RMSE")

# %%
#| echo: false
rmse_before_1step = fit["rmse"]
rmse_before_sim = fit["rmse_sim"]

# %% [markdown]
# Plot the one-step residuals:
# %%
plot_residuals(fit, name=f"C{room}", top=["Tset"]);

# %% [markdown]
# There seems to be some regularly spaces peaks, but first let's check the auto-correlation function.
#
# Is the ACF of the one-step residuals significant?
# %%
plot_acf(fit, name=f"C{room} sigmoid");

# %% [markdown]
# Yep, significant ACF, with an exponential decay pattern...more AR is needed! Adding one more AR lag is like adding one more state in a state-space model: E.g. having one state allows for only one (averaged) response, where as with to two states (or two AR lags) enables the model to handle both a fast and a slow response.

# %% [markdown]
# ### Add one more AR lag
# Count up the AR term:
# %%
model = {
    "AR": 2,
    "Intercept": "one",
    "Ambient": "Ta - Ti",
    "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
}
# Fit it to the data 
fit = fitmodel(df, "Ti", model)

# %% [markdown]
# And plot the ACF of the one-step residuals:
# %% 
plot_acf(fit, name=f"C{room} sigmoid");
# %% [markdown]
# Yes, no more significant ACF left, so for now we are happy on capturing the dynamics:)

# %% [markdown]
# Check the residuals again, also, since we didn't add a solar part to the model, plot the measured solar (i.e. global radiation). Can we spot any relations?:
# %%
plot_residuals(fit, name=f"C{room}", top=["Tset"], inputs=["Ps"]);
# %% [markdown]
# It is not easy to see if there is an impact from solar.

# %% [markdown]
# #### Check residuals for solar impact
# Check for patterns over the day, focus on relation to solar.
#
# Plot residuals on sunny against cloudy days, side by side on the same scales:
# %%
plot_daily_residuals(fit, df, "Ps", 3.0, ["above", "below"],
                     name=f"Room C{room}", unit="kW/m²", daily_unit="kWh/m²");
# %% [markdown]
# A slight morning bump in the residuals on sunny days only points to a direct solar gain.


# %% [markdown]
# ### Add a solar part
# It is fitted with a spline function of the time of day. The knot points position are optimized:

# %%
model = {
    "AR": 2,
    "Intercept": "one",
    "Ambient": "Ta - Ti",
    "Solar": "s(timeofday, k=7, knots='free') * Ps",
    "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
}

# Fit it to the data 
fit = fitmodel(df, "Ti", model)

# %% [markdown]
# Again the residuals over the time of day for sunny and less sunny days:
# %%
plot_daily_residuals(fit, df, "Ps", 3.0, ["above", "below"],
                     name=f"Room C{room}", unit="kW/m²", daily_unit="kWh/m²");
# %% [markdown]
# The morning bump is clearly reduced.

# %% [markdown]
# Check the one-step residuals and the inputs again:
# %%
plot_residuals(fit, name=f"C{room} sigmoid", top=["Tset"],
               inputs=["Ta", "Ps"]);
# %% [markdown]
# No clear patterns are left in the residuals, only a few peaks, it could be further investigated what goes on there, but we leave it for now.


# %% [markdown]
# Plot the simulation (multi-step prediction with known inputs):
# %%
plot_simulation(fit, name=f"C{room} sigmoid", top=["Tset"],
                inputs=["Ta", "Ps"]);
# %% [markdown]
# The lower plots are the contributions of each term in the model.

# %%
#| echo: false
#| output: asis
print(f"Check the RMSEs and see that they are considerably lower (before, one-step "
      f"RMSE: {rmse_before_1step:.4f}, simulation RMSE: {rmse_before_sim:.3f})")
# %%
print_fit(fit, "RMSE")

# %% [markdown]
# The solar part is a "gA daily curve", hence a coefficient from global radiation (i.e. horizontal) to the effect on the air temperature (i.e. what enters the room). The Sigmoid is the heating part, which is modelling a proportional thermostatic control:
# %%
plot_blocks(fit);
# %% [markdown]
# The room is clearly hit by direct sun in the morning.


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
# ## All rooms
#
# Because the model is just a dict, fitting the same model to every room is
# a loop. Some rooms fit much better than others: the model assumes one
# radiator controlled by the room's own thermostat, which may not hold
# everywhere.

# %%
rows = []
for r in available_rooms(data):
    try:
        f = fitmodel(room_frame(data, r), "Ti", model_sigmoid)
        rows.append(fit_row(f, f"C{r}"))
    except Exception as err:          # e.g. too many missing values
        print(f"C{r}: {err}")
rooms_table = pd.DataFrame(rows).set_index("model")
rooms_table[["success", "S", "rmse_onestep", "rmse"]].sort_values("rmse").round(4)

# %% [markdown]
# ## Testing: three versions of the contribution
#
# The same fit with the three choices of `contribution=`:
#
# - `"sample"` (default): sum(theta) * input, °C per sample.
# - `"gain"`: the input times the DC gain of the term,
#   sum(theta) / (1 - sum of the AR coefficients), °C in steady state. The AR
#   panel is -Ti.
# - `"gain_loop"`: as `"gain"`, but the Ti in `Ambient` (Ta - Ti) is moved to
#   the left-hand side, so the denominator is 1 - sum(a) + sum(theta_Ambient),
#   and the Ambient panel shows only gain * Ta.

# %%
for kind in ["sample", "gain", "gain_loop"]:
    plot_simulation(fit_sigmoid, name=f"C{room} sigmoid, contribution={kind!r}",
                    top=["Tset"], contribution=kind)
# The denominators of the two gains
a_sum = fit_sigmoid["theta"][fit_sigmoid["theta_of"]["AR"]].sum()
amb_sum = fit_sigmoid["theta"][fit_sigmoid["theta_of"]["Ambient"]].sum()
print(f"1 - sum(a) = {1 - a_sum:.5f}  (gain)")
print(f"1 - sum(a) + sum(theta_Ambient) = {1 - a_sum + amb_sum:.5f}  (gain_loop)")


# %% [markdown]
# ## The heat load of the building
#
# The district heating meter measures the heat load of the whole building,
# `Pheat` [kW]: the heat delivered in each 30 min, as a mean power. It
# covers the radiators of all rooms, also those without sensors, and the
# ventilation.
#
# As a start, the heat load is modelled by linear regression on what the
# radiator of each modelled room delivers. For each room, the room model is
# fitted, and the `Heating` term's contribution is taken: the term times the
# sum of its coefficients, `contribution(fit, "Heating")`, in °C per 30 min.
# That is the heat from the radiator divided by the heat capacity of the room,
# so the regression coefficient of a room is about its heat capacity:
#
# Pheat(k) = b0 + sum over the rooms of b_room * Heating_room(k) + e(k)
#
# with b_room in kW per (°C per 30 min), i.e. b_room * 0.5 h is the heat
# capacity in kWh/°C. b0 takes the heat that the modelled rooms don't
# explain, e.g. the ventilation and the other rooms.

# %%
heating = {}
room_fits = {}
for r in available_rooms(data):
    try:
        f = fitmodel(room_frame(data, r), "Ti", model_sigmoid)
        room_fits[f"C{r}"] = f
        heating[f"C{r}"] = contribution(f, "Heating")
    except Exception as err:          # e.g. too many missing values
        print(f"C{r}: {err}")
heating = pd.DataFrame(heating, index=data.index)
heating.describe().T[["mean", "min", "max"]].round(3)

# %% [markdown]
# ### The simulation of each room
#
# Click a room to show its simulation, as `plot_simulation()` draws it. The
# simulation RMSE is given after the name.

# %%
#| output: asis
from IPython.display import display

for name, f in room_fits.items():
    print(f"\n<details><summary>{name}: simulation RMSE {f['rmse_sim']:.3f} °C</summary>\n",
          flush=True)
    fig = plot_simulation(f, name=f"{name} sigmoid", top=["Tset"], inputs=["Ta", "Ps"])
    display(fig)
    plt.close(fig)                    # or the figure is shown again at the end of the cell
    print("\n</details>\n", flush=True)

# %% [markdown]
# The regression, by least squares, on the same 30-min rows (the heating of
# each room at time k against the heat delivered in the 30 min up to k: this
# alignment fits clearly better than one sample earlier or later):

# %% [markdown]
# First the data of the regression: the heating term of each room and the
# heat load of the building, over time (click a figure to zoom):

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                         gridspec_kw={"height_ratios": [1, 2]})
axes[0].plot(data["time"], data["Pheat"], color="black", lw=1)
axes[0].set_ylabel("Pheat [kW]")
colors = plt.cm.tab20(np.linspace(0, 1, heating.shape[1]))
for (name, col), c in zip(heating.items(), colors):
    axes[1].plot(data["time"], col, lw=0.8, color=c, label=name)
axes[1].set_ylabel("Heating [°C per 30 min]")
axes[1].set_xlabel("Time")
axes[1].legend(ncol=1, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
for ax in axes:
    ax.grid(alpha=0.4)
fig.suptitle("Heat load of the building and the heating term of each room")
fig.tight_layout()

# %% [markdown]
# And all against all: the heat load and the heating of every room. Strongly
# correlated rooms are hard to tell apart in the regression. Hover over a
# point to see its values, and drag a box in a panel to select points: they
# are then marked in all panels. Double-click to clear the selection.

# %%
import plotly.graph_objects as go
import plotly.io as pio
pio.renderers.default = "notebook"   # plotly.js only once in the page, not once per figure

pairs = pd.concat([data["Pheat"].rename("Pheat"), heating], axis=1)
fig = go.Figure(go.Splom(
    dimensions=[dict(label=name, values=pairs[name].astype("float32")) for name in pairs],
    text=data["time"].dt.strftime("%Y-%m-%d %H:%M"),
    marker=dict(size=2, color="steelblue", opacity=0.4),
    diagonal_visible=False, showupperhalf=False))
fig.update_layout(title="Pairs plot: the heat load and the heating term of each room",
                  width=1100, height=1100, dragmode="select", hovermode="closest",
                  font=dict(size=9))
for i in range(1, pairs.shape[1] + 1):     # the splom's axes are xaxis, xaxis2, ...
    k = "" if i == 1 else str(i)
    fig.layout["xaxis" + k] = dict(showticklabels=False)
    fig.layout["yaxis" + k] = dict(showticklabels=False)
fig.show()

# %% [markdown]
# The regression:

# %%
X = np.column_stack([np.ones(len(heating)), heating.to_numpy()])
y = data["Pheat"].to_numpy(float)
ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
heat_pred = X @ b
e = y - heat_pred
print(f"RMSE {np.sqrt(np.nanmean(e ** 2)):.2f} kW, "
      f"R² {1 - np.nanvar(e) / np.nanvar(y[ok]):.3f}, mean heat load {np.nanmean(y):.1f} kW")
coefs = pd.DataFrame({"b [kW per °C/30 min]": b[1:],
                      "heat capacity b * 0.5 h [kWh/°C]": b[1:] * 0.5},
                     index=heating.columns)
print(f"b0 = {b[0]:.2f} kW")
coefs.round(2)

# %% [markdown]
# Where the rooms are in the building:
#
# ![Floor plans of Borgerskolen with the room names (C. G. Bruun, *Optimization
# of Building Operation using high-resolution sensor data*, MSc thesis, DTU
# Civil Engineering, 2019).](floorplan.png)

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(data["time"], y, color="black", lw=1, label="Pheat measured")
axes[0].plot(data["time"], heat_pred, color="orangered", lw=1,
             label="regression on the rooms' heating")
axes[0].set_ylabel("Pheat [kW]")
axes[0].legend(fontsize=9)
axes[1].plot(data["time"], e, color="grey", lw=0.8)
axes[1].axhline(0, color="black", lw=0.6)
axes[1].set_ylabel("residual [kW]")
axes[1].set_xlabel("Time")
for ax in axes:
    ax.grid(alpha=0.4)
fig.suptitle("Heat load of the building from the heating of the modelled rooms")
fig.tight_layout()

# %% [markdown]
# The same, interactively, with each room's estimated share of the heat load:
# its heating term times its coefficient, `X * b`, in kW. Click a room in the
# legend to hide or show it, double-click to show it alone. Drag a box to
# zoom, and double-click the plot to zoom out again.

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

contrib = pd.DataFrame(X * b, columns=["b0"] + list(heating.columns), index=data.index)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[1/3, 2/3],
                    vertical_spacing=0.04)
fig.add_trace(go.Scatter(x=data["time"], y=data["Pheat"], name="Pheat",
                         line=dict(color="black", width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=data["time"], y=contrib.sum(axis=1, min_count=1),
                         name="predicted", line=dict(color="orangered", width=1)),
              row=1, col=1)
for name in heating.columns:
    fig.add_trace(go.Scatter(x=data["time"], y=contrib[name], name=name,
                             line=dict(width=1)), row=2, col=1)
fig.add_trace(go.Scatter(x=data["time"], y=contrib["b0"], name="b0",
                         line=dict(color="grey", width=1, dash="dash")), row=2, col=1)
fig.update_yaxes(title_text="Pheat [kW]", row=1, col=1)
fig.update_yaxes(title_text="share of Pheat [kW]", row=2, col=1)
fig.update_layout(title="Each room's estimated share of the heat load", height=700)
fig.show()

# %% [markdown]
# ### The coefficients and the size of the rooms
#
# If b_room is about the heat capacity of the room, it should grow with the
# size of the room. The heat a radiator can give also sets how much a room's
# heating term weighs in the heat load, so the installed radiator power is
# compared as well, and the external wall, through which the room loses its
# heat. All come from C. G. Bruun, *Optimization of Building Operation using
# high-resolution sensor data*, MSc thesis, DTU Civil Engineering, 2019:
#
# - **Floor area [m²]**, approximate: measured in pixels on the floor plans
#   (Figure 6), and scaled so that the outlines of the ground and 1st floor
#   match their gross floor areas (Table 3: 566.9 and 568.9 m²). The two
#   floors give the same scale within 3 %. The hallways C0.08 and C0.11 are
#   one space, split at the corner.
# - **External wall [m]**, approximate: the length of the room's outline that
#   lies within about 1 m of the outside on the same floor plans. The thesis
#   gives no room heights, so this is a length, not an area; the external
#   wall area is the length times the storey height. C2.01 and C2.04 are
#   attic rooms: theirs is the knee wall under the sloped roof.
# - **Radiator power [kW]**: the sum of the nominal outputs of the room's
#   radiators at 70/40/20 °C (Appendix H). C0.07A has none listed.
#
# The standard errors of b come from the regression above.

# %%
room_info = pd.DataFrame({
    #         area [m²]  external wall [m]  radiators [W]
    "C0.01":  (32, 11.2, [1541]),
    "C0.06":  (49,  9.0, [1541] * 2),
    "C0.07":  (52, 10.2, [1541] * 3),
    "C0.07A": (12,  5.9, []),
    "C0.08":  (54, 13.1, [1541, 1541, 832]),
    "C0.11":  (56, 21.8, [832] * 4),
    "C0.13":  (44, 10.1, [718] * 3),
    "C0.15":  (46, 14.3, [1720] * 3),
    "C1.00":  (48, 18.9, [1541] * 2),
    "C1.02":  (51,  9.6, [1541] * 2),
    "C1.03":  (33,  6.0, [1541] * 2),
    "C1.04":  (58, 18.6, [893, 774, 774]),
    "C1.08":  (45,  8.5, [718] * 3),
    "C1.09":  (45, 14.3, [832] * 3),
    "C1.12":  (50, 14.6, [1720] * 3),
    "C2.01":  (28,  7.5, [717] * 3),
    "C2.04":  (72, 16.7, [717] * 8),
}, index=["area [m²]", "external wall [m]", "radiators"]).T
room_info["radiator power [kW]"] = room_info["radiators"].map(sum) / 1000
variables = ["area [m²]", "external wall [m]", "radiator power [kW]"]

# Standard errors of b, from the residual variance and (X'X)^-1
n, p = X[ok].shape
sigma2 = e[ok] @ e[ok] / (n - p)
se = np.sqrt(sigma2 * np.diag(np.linalg.pinv(X[ok].T @ X[ok])))
coefs["se b"] = se[1:]

comp = coefs.join(room_info[variables]).astype(float)
comp[["b [kW per °C/30 min]", "se b"] + variables].round(2)

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, col in zip(axes, variables):
    ax.errorbar(comp[col], comp["b [kW per °C/30 min]"], yerr=2 * comp["se b"],
                fmt="o", color="steelblue", ecolor="lightsteelblue", capsize=2)
    for name, row in comp.iterrows():
        ax.annotate(name, (row[col], row["b [kW per °C/30 min]"]),
                    xytext=(3, 3), textcoords="offset points", fontsize=8)
    r = np.corrcoef(comp[col], comp["b [kW per °C/30 min]"])[0, 1]
    ax.set_title(f"correlation {r:.2f}")
    ax.set_xlabel(col)
    ax.axhline(0, color="black", lw=0.6)
    ax.grid(alpha=0.4)
axes[0].set_ylabel("b [kW per °C/30 min]  (± 2 se)")
fig.suptitle("Regression coefficients of the heat load against the size of the rooms")
fig.tight_layout()

# %% [markdown]
# The three together, by least squares weighted with 1 / se², so that the
# uncertain coefficients count less:

# %%
Z = np.column_stack([np.ones(len(comp)), comp[variables]])
w = 1 / comp["se b"].to_numpy()
Zw = Z * w[:, None]
g, *_ = np.linalg.lstsq(Zw, comp["b [kW per °C/30 min]"].to_numpy() * w, rcond=None)
se_g = np.sqrt(np.diag(np.linalg.inv(Zw.T @ Zw)))
pd.DataFrame({"estimate": g, "se": se_g}, index=["intercept"] + variables).round(2)
