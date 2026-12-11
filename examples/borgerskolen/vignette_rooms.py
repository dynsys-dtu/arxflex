# %% [markdown]
# ---
# title: "arxflex: all rooms and the heat load of the building"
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
# [Part 1: introduction](vignette.html) · [Part 2: specifying and analysing a model](vignette_models.html) · **Part 3: all rooms and the heat load**
#
# This part fits the same model to every room, and models the heat load
# of the whole building from the heating of the rooms.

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
# The model is the sigmoid model of [part 2](vignette_models.html):

# %%
model_sigmoid = {
    "AR": 2,
    "Intercept": "one",
    "Ambient": "Ta - Ti",
    "Solar": "s(timeofday, k=7, knots='free') * Ps",
    "Heating": "v(sigmoid, Tset - Ti) * (Tfor - Ti)",
}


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
# ### Rooms with a constant set-point
#
# The heating term is only identifiable when the set-point moves. Two rooms
# kept their set-point all month:

# %%
pd.DataFrame({f"C{r}": {"set-point values": data["Tset_C" + r].nunique(),
                        "set-point changes": int((data["Tset_C" + r].diff().abs() > 0).sum()),
                        "min": data["Tset_C" + r].min(), "max": data["Tset_C" + r].max()}
              for r in available_rooms(data)}).T

# %% [markdown]
# With `Tset` fixed at 22 °C, the heating term
# `v(sigmoid, 22 - Ti) * (60 - Ti)` is a function of Ti alone, and the AR
# terms are lags of the same Ti. The model can then not tell the radiator
# from the room's own dynamics, and uses the heating term as an extra
# function of Ti: its two coefficients come out large and of opposite
# signs. Below, for the two rooms and for C1.08 (which has set-point steps):
# how much of the heating term a polynomial in Ti explains, and the
# simulation RMSE of the model with and without the heating term, with
# 2 and 1 AR lags.

# %%
from arxflex.contribution import reg_column

solar = "s(timeofday, k=7, knots='free') * Ps"
candidates = {
    "AR2 + heating": dict(model_sigmoid),
    "AR1 + heating": {**model_sigmoid, "AR": 1},
    "AR2, no heating": {k: v for k, v in model_sigmoid.items() if k != "Heating"},
    "AR1, no heating": {**{k: v for k, v in model_sigmoid.items() if k != "Heating"}, "AR": 1},
}
rows = []
for r in ["1.02", "1.03", "1.08"]:
    dfr = room_frame(data, r)
    for label, m in candidates.items():
        f = fitmodel(dfr, "Ti", m)
        row = {"room": f"C{r}", "model": label, "sim RMSE": f["rmse_sim"],
               "AR sum": f["theta"][f["theta_of"]["AR"]].sum()}
        if "Heating" in m:
            h = reg_column(f, "Heating")
            Ti = dfr["Ti"].to_numpy()
            P = np.column_stack([np.ones(len(Ti)), Ti, Ti ** 2, Ti ** 3])
            okr = np.isfinite(h) & np.all(np.isfinite(P), axis=1)
            br, *_ = np.linalg.lstsq(P[okr], h[okr], rcond=None)
            row["R² of heating term on Ti, Ti², Ti³"] = 1 - np.var(h[okr] - P[okr] @ br) / np.var(h[okr])
            row["heating coefficients"] = np.round(f["theta"][f["theta_of"]["Heating"]], 4)
        rows.append(row)
pd.DataFrame(rows).set_index(["room", "model"]).round(4)

# %% [markdown]
# In C1.02 and C1.03 the heating term is fully explained by Ti (R² = 1),
# against R² 0.07 in C1.08. Without the heating term, the two rooms simulate
# as well as with it, and the AR coefficients sum to sensible values: with a
# fixed set-point, the thermostat's effect is part of the room's dynamics
# and its intercept. In C1.08 leaving the heating out makes the simulation
# clearly worse.
#
# So for C1.02 and C1.03 a model works for Ti, but it gives no heating
# signal: neither the scale nor the sign of the heating can be estimated
# from the room alone.

# %% [markdown]
# ## Testing: three versions of the contribution
#
# The sigmoid model of room C0.06 with the three choices of `contribution=`:
#
# - `"sample"` (default): sum(theta) * input, °C per sample.
# - `"gain"`: the input times the DC gain of the term,
#   sum(theta) / (1 - sum of the AR coefficients), °C in steady state. The AR
#   panel is -Ti.
# - `"gain_loop"`: as `"gain"`, but the Ti in `Ambient` (Ta - Ti) is moved to
#   the left-hand side, so the denominator is 1 - sum(a) + sum(theta_Ambient),
#   and the Ambient panel shows only gain * Ta.

# %%
fit_sigmoid = fitmodel(df, "Ti", model_sigmoid)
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
# Pheat(k) = b0 + sum over the rooms of b_room * Heating_room(k)
#           + b_vent * vent(k) + e(k)
#
# with b_room in kW per (°C per 30 min), i.e. b_room * 0.5 h is the heat
# capacity in kWh/°C. `Pheat` also covers the heating coil of the
# ventilation, so the opening of its valve, vent(k) [%] (the channel
# `HX_VE_ValveState_dh_ltech`), is a regressor too. b0 takes the heat that
# the rest doesn't explain, e.g. the rooms without sensors.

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

# %% [markdown]
# The heating terms of C1.02 and C1.03 are not usable as they are (see
# above). Their valve opening still tells when the radiator is on, as it
# depends on how far Ti is below 22 °C. So they get a borrowed signal: the
# same term, `v(22 - Ti) * (60 - Ti)`, with the valve curve of C1.08 and the
# median sum of the heating coefficients of the other rooms. Its scale is a
# guess; in the regression below each room's b sets it.

# %%
constant_tset = [nm for nm in heating.columns if data["Tset_" + nm].nunique() == 1]
valve_ref = room_fits["C1.08"]["functions"]["Heating"]
theta_heating_median = np.median([np.sum(f["theta"][f["theta_of"]["Heating"]])
                                  for nm, f in room_fits.items() if nm not in constant_tset])
for nm in constant_tset:
    fr = room_frame(data, nm[1:])
    heating[nm] = (theta_heating_median * np.asarray(valve_ref((fr["Tset"] - fr["Ti"]).to_numpy()), float)
                   * (fr["Tfor"] - fr["Ti"]).to_numpy())
print("borrowed signal for", constant_tset)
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
vent = data["HX_VE_ValveState_dh_ltech"].to_numpy(float)   # ventilation valve [%]

def design(H):
    """The regressors of Pheat: [1, the heating of each room, the ventilation valve]."""
    return np.column_stack([np.ones(len(H)), np.asarray(H, float), vent])

X = design(heating)
y = data["Pheat"].to_numpy(float)
ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
heat_pred = X @ b
e = y - heat_pred
print(f"RMSE {np.sqrt(np.nanmean(e ** 2)):.2f} kW, "
      f"R² {1 - np.nanvar(e) / np.nanvar(y[ok]):.3f}, mean heat load {np.nanmean(y):.1f} kW")
coefs = pd.DataFrame({"b [kW per °C/30 min]": b[1:-1],
                      "heat capacity b * 0.5 h [kWh/°C]": b[1:-1] * 0.5},
                     index=heating.columns)
print(f"b0 = {b[0]:.2f} kW, b_vent = {b[-1]:.3f} kW per % of the ventilation valve")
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

contrib = pd.DataFrame(X * b, columns=["b0"] + list(heating.columns) + ["ventilation"],
                       index=data.index)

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
fig.add_trace(go.Scatter(x=data["time"], y=contrib["ventilation"], name="ventilation",
                         line=dict(color="grey", width=1)), row=2, col=1)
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
coefs["se b"] = se[1:-1]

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

# %% [markdown]
# ### Other versions of the heating term
#
# The regression above uses `contribution(fit, "Heating")`: the heating term
# evaluated on the measured Ti, as in the one-step prediction, times the sum
# of its coefficients. Two other versions, from the same room fits:
#
# - **simulated Ti:** the term evaluated on the room's simulated temperature
#   instead of the measured one, times the sum of its coefficients.
# - **lagged sum:** what the term adds to the one-step prediction of Ti(k),
#   each lag with its own coefficient: theta_1 * term(k-2) + theta_2 *
#   term(k-1). When the two coefficients have opposite signs, as in most
#   rooms, this is dominated by the change of the term from one sample to
#   the next.
#
# Each version is shifted by -1, 0 and +1 samples against `Pheat`, as the
# timing of the heat meter is not exact. As above, the ventilation valve is
# a regressor too, and C1.02 and C1.03 have the borrowed signal in all
# versions.

# %%
from arxflex.contribution import reg_column

def heating_on_simulation(f, name="Heating"):
    """The term evaluated on the simulated output, times the sum of its coefficients."""
    cm = f["compiled"]
    for term, sl in zip(cm.terms, cm.slices):
        if term.name == name:
            x = term.bind({**cm.columns, f["y"]: f["sim"]}).column(f["params"][sl])
            return np.sum(f["theta"][f["theta_of"][name]]) * np.asarray(x, float)
    raise KeyError(name)

def heating_lagged(f, name="Heating"):
    """sum_i theta_i * term(k - q + i): what the term adds to the one-step
    prediction of the output at k (the lags are oldest first)."""
    x = reg_column(f, name)
    theta = f["theta"][f["theta_of"][name]]
    q = len(theta)
    out = np.full(len(x), np.nan)
    for k in range(q, len(x)):
        out[k] = theta @ x[k - q:k]
    return out

versions = {
    "contribution()": heating,
    "simulated Ti": pd.DataFrame({nm: heating_on_simulation(f) for nm, f in room_fits.items()},
                                 index=data.index),
    "lagged sum": pd.DataFrame({nm: heating_lagged(f) for nm, f in room_fits.items()},
                               index=data.index),
}
for label in ("simulated Ti", "lagged sum"):    # the rooms with a constant set-point:
    versions[label][constant_tset] = heating[constant_tset]   # the borrowed signal in all

rows, coef_versions = [], {}
for label, H in versions.items():
    for shift in (-1, 0, 1):
        Xv = design(H.shift(shift))
        okv = np.all(np.isfinite(Xv), axis=1) & np.isfinite(y)
        bv, *_ = np.linalg.lstsq(Xv[okv], y[okv], rcond=None)
        ev = y[okv] - Xv[okv] @ bv
        rows.append({"heating term": label, "shift": shift, "rows": okv.sum(),
                     "RMSE [kW]": np.sqrt(np.mean(ev ** 2)),
                     "R²": 1 - ev.var() / y[okv].var()})
        coef_versions[(label, shift)] = bv[1:-1]
fit_versions = pd.DataFrame(rows)
fit_versions.round(3)

# %% [markdown]
# The coefficients b of each version, at its best shift:

# %%
best = fit_versions.loc[fit_versions.groupby("heating term", sort=False)["R²"].idxmax()]
pd.DataFrame({f"{v} (shift {s:+d})": coef_versions[(v, s)]
              for v, s in zip(best["heating term"], best["shift"])},
             index=heating.columns).round(1)

# %% [markdown]
# #### Fractional shifts
#
# The shifts above are whole samples. `lag(x, d)` from arxflex lags by any
# real d, interpolating between the two nearest whole lags:
# lag(x, 0.2) = 0.8 * x(t) + 0.2 * x(t-1). A negative d leads. Scanning d
# shows where the timing of the heat meter fits best.

# %%
from arxflex import lag

def regression_r2(H, d):
    """R² of Pheat regressed on the columns of H lagged by d samples."""
    Xd = design(lag(H, d))
    okd = np.all(np.isfinite(Xd), axis=1) & np.isfinite(y)
    bd, *_ = np.linalg.lstsq(Xd[okd], y[okd], rcond=None)
    ed = y[okd] - Xd[okd] @ bd
    return 1 - ed.var() / y[okd].var()

shifts = np.round(np.arange(-1.5, 1.51, 0.05), 2)
scan = pd.DataFrame({label: [regression_r2(H, d) for d in shifts] for label, H in versions.items()},
                    index=pd.Index(shifts, name="lag d [samples]"))

fig, ax = plt.subplots(figsize=(8, 4))
for label in scan:
    ax.plot(scan.index, scan[label], label=label)
    d_best = scan[label].idxmax()
    ax.plot(d_best, scan[label].max(), "o", color=ax.lines[-1].get_color())
ax.set_xlabel("lag d of the heating terms [samples of 30 min]")
ax.set_ylabel("R² of the regression of Pheat")
ax.legend()
ax.grid(alpha=0.4)
ax.set_title("The fit against the timing of the heating terms (best marked)")
fig.tight_layout()

pd.DataFrame({"best lag d": scan.idxmax(), "R²": scan.max(), "R² at d = 0": scan.loc[0.0]}).round(3)

# %% [markdown]
# #### A lag for each room
#
# The rooms sit at different places in the heating pipes, so the heat
# delivered at the meter may reach each radiator at a different time. Here
# each room's heating term (the `contribution()` version) gets its own lag
# d_room. With the lags fixed the regression is linear, so the lags are
# found one room at a time: each tries every d on the grid, with the other
# rooms' lags fixed, and keeps the best, until no lag changes.
# The lags add 17 parameters, so the R² gained should be large to count.

# %%
def lagged_design(H, d_rooms):
    """[1, lag(H[room], d_room) for each room, the ventilation valve]"""
    return design(np.column_stack([lag(H[c].to_numpy(), d) for c, d in zip(H.columns, d_rooms)]))

def r2_of(Xd):
    okd = np.all(np.isfinite(Xd), axis=1) & np.isfinite(y)
    bd, *_ = np.linalg.lstsq(Xd[okd], y[okd], rcond=None)
    ed = y[okd] - Xd[okd] @ bd
    return 1 - ed.var() / y[okd].var(), bd

d_rooms = np.zeros(heating.shape[1])
r2_room_lags = r2_of(lagged_design(heating, d_rooms))[0]
for sweep in range(30):
    changed = False
    for j in range(len(d_rooms)):
        trials = []
        for d in shifts:
            dj = d_rooms.copy()
            dj[j] = d
            trials.append(r2_of(lagged_design(heating, dj))[0])
        best_d = shifts[int(np.argmax(trials))]
        if best_d != d_rooms[j] and max(trials) > r2_room_lags + 1e-9:
            d_rooms[j], r2_room_lags, changed = best_d, max(trials), True
    if not changed:
        break
print(f"{sweep + 1} sweeps; R² {regression_r2(heating, 0.0):.3f} with no lag, "
      f"{scan['contribution()'].max():.3f} with one lag for all rooms, "
      f"{r2_room_lags:.3f} with a lag for each room")

b_room_lags = r2_of(lagged_design(heating, d_rooms))[1]
pd.DataFrame({"lag d [samples]": d_rooms, "lag [min]": d_rooms * 30,
              "b, no lag": coefs["b [kW per °C/30 min]"],
              "b, lag for each room": b_room_lags[1:-1]},
             index=heating.columns).round(2)
