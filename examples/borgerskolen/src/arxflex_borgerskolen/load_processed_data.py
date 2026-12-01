from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).resolve().parent / "borgerskolen_experiment.csv"


def load_processed_data(path=None, weather_shift=2):
    """Load borgerskolen_experiment.csv: the notebook's `proccessed_data`,
    followed by the building's other channels, e.g. the heat load `Pheat`
    [kW] (see the README of the example). 30-min data, 2021-03-01 00:30 to
    2021-03-27 23:30 UTC, 1295 rows.

    path : the CSV to read; by default the copy installed with this package.
    weather_shift : samples by which the weather data, the outdoor
        temperature `Ta` and the global radiation `Ps`, are moved earlier
        to align them with the building data: row k then holds the weather
        of row k + weather_shift. The default 2 is one hour, and leaves the
        last 2 rows of Ta and Ps missing (NaN). 0 gives the data as in the
        CSV, as the original notebook used it (check_fitmodel.py compares
        with the legacy fits on that).
    """
    data = pd.read_csv(DATA_FILE if path is None else path, index_col=0)
    data["time"] = pd.to_datetime(data["time"])
    if weather_shift:
        for col in ("Ps", "Ta"):
            data[col] = data[col].shift(-weather_shift)
    return data
