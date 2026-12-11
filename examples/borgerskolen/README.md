# arxflex-borgerskolen

Example data for [arxflex](https://github.com/dynsys-dtu/arxflex): 30-min room temperatures and
thermostat set-points for 16 rooms in Borgerskolen, 1-27 March 2021, with
outdoor temperature and global radiation from DMI station 06188 (Sjaelsmark),
and the building's other channels: the district heating meter (heat load
`Pheat` in kW), heat exchangers, ventilation, electricity and water meters,
and the room sensors (CO2, humidity, light, motion).

```python
from arxflex_borgerskolen import load_processed_data, available_rooms, temperature_column

data = load_processed_data()
available_rooms(data)             # ['0.06', '0.07', ...]
```

## Vignette

The vignette is a worked example of arxflex on this data, in three parts:

- `vignette.py`: the data, and a first model of one room, built up step by step.
- `vignette_models.py`: the model term by term, the simulation, residuals and
  estimated functions, other model structures, and validation on unseen data.
- `vignette_rooms.py`: all rooms, and the heat load of the building from the
  heating of the rooms.

Each is a Python script with `# %%` cells, and runs on its own. They share
`vignette_header.html`, the style and the click-to-zoom script of the pages.
Run them cell by cell, or render each, e.g.:

```sh
quarto render vignette.py                    # HTML page with the figures
jupytext --to ipynb --execute vignette.py    # or an executed notebook
```

Quarto needs `nbformat`, `nbclient` and `ipykernel` in its Python.

## The data

`borgerskolen_experiment.csv` was made from the raw 15-min building data of
Borgerskolen and the DMI observations, resampled to 30 min. The raw data and
the script that builds the file are not part of this repository. The DMI data
were downloaded in 2026 from DMI's open data API (v2); the original analysis
used the older v1 API, which no longer exists.

The columns of the original analysis come first, rebuilt as it made them,
except the weather: the original analysis had `Ta` and `Ps` one hour late
(DMI's time stamps turned into Danish local time, UTC+1, next to the UTC
building data). Here they are in UTC, with the same 30-min rules: `Ps` is
the mean of the 30 min up to the time stamp, and `Ta` DMI's mean of the hour
up to the time stamp, the mean of the neighbouring hours at the half hours.
The original's values are kept as `Ta_notebook` and `Ps_notebook`, and
`Ta_minus_Ti_C*` uses the UTC `Ta`.
The other channels follow, with the names of the raw data:

| prefix | what |
|---|---|
| `DH_ME_` | district heating meter of the building: `Total` (MWh, as read) and `Delta` (MWh per 30 min), the volume `TotalVolume` / `DeltaVolume` (m³), forward and return temperature |
| `HX_RC_`, `HX_VE_` | the heat exchangers, probably of the radiator and the ventilation circuit: valve state, forward temperature and its set-point, return temperatures |
| `BL_VE_` | ventilation unit |
| `EL_ME_`, `WA_ME_` | electricity and water meters |
| `Pipe_x*_` | pipe temperatures |
| `WE_AIR_Te` | outdoor temperature measured at the building |
| `Room_C*_CO2`, `_Humidity`, `_Light`, `_Motion`, `_Soundlevel*` | room sensors |
| `Pheat` | heat load of the building [kW], from `DH_ME_Delta__northq` |

Meter deltas (`*Delta*`) are the consumption in the 30 min up to the time
stamp; the other channels are the value at the time stamp. Missing values
are kept, and channels that are empty or constant in March 2021 are left
out. The units are not documented in the raw data: MWh and m³ are inferred
(the volume times the forward-return temperature difference gives about the
same power as the heat meter), so check them before relying on them.

The data are licensed under CC BY 4.0; the weather data are from the Danish
Meteorological Institute (DMI). See [`DATA_LICENSE.md`](https://github.com/dynsys-dtu/arxflex/blob/main/examples/borgerskolen/DATA_LICENSE.md).

## Folders (repository only, not installed)

- `legacy/`: the original notebook `ARXmodelling_experiment.ipynb` and the
  hand-written models ported from it. `check_fitmodel.py` shows that
  `arxflex.fitmodel()` reproduces them.

Run the scripts from a clone with both packages installed
(`pip install -e . -e examples/borgerskolen` in the repository root).
