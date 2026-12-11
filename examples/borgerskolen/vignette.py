# %% [markdown]
# ---
# title: "arxflex: modelling room temperatures in Borgerskolen"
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
# **Part 1: introduction** · [Part 2: specifying and analysing a model](vignette_models.html) · [Part 3: all rooms and the heat load](vignette_rooms.html)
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
# The vignette has three parts: vignette.py, vignette_models.py and
# vignette_rooms.py, each rendered on its own. They share
# vignette_header.html (the style and the click-to-zoom script).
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
# Next: [part 2, specifying and analysing a model](vignette_models.html).
