The Model Context Protocol (MCP) lets AI models like [Claude](https://platform.claude.com/docs/en/models/overview) use external tools and data through a standard interface. In a [previous article](https://www.griddb.net/en/blog/creating-a-griddb-mcp-server-for-crud-operations/), our MCP server let Claude add, read, change, and remove GridDB records with SQL. That server works well for single records. However, time-series data needs a different kind of analysis. A question such as "How did this turbine perform last month?" needs readings grouped into time buckets, smoothed over time, or compared between two periods. If the AI model writes all of these queries itself, it needs to know GridDB's time-series syntax. It can also easily make mistakes.

In this tutorial, we use the FastMCP library to give Claude an MCP server built for time-series analysis on GridDB. The server gives Claude six tools. These tools downsample readings, calculate moving averages, compare two periods, summarize energy production, and list stop events. We will use a year of 10-minute readings from the six turbines of the Kelmarsh wind farm in the UK. Finally, we will connect the server to Claude Desktop and ask Claude questions about the performance of the wind farm in plain English.

**Note:** You can download the MCP server code from this [GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Building%20a%20GridDB%20MCP%20Server%20for%20Time-Series%20Analysis%20with%20Claude).

**Prerequisites:**

Before you begin, set up the following:

- GridDB Cloud. Subscribe to it on the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo) and pick the free plan for experiments or the pay-as-you-go plan for real workloads. Use the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) for adding a database user and allowing your IP address.

- An application that can act as an MCP client. We use [Claude Desktop](https://www.claude.com/download) in this article, and its free plan is all you need to try the server. You can also write your own client.

## Why Time-Series Tools for MCP

Our previous MCP server gave Claude general SQL tools. Claude wrote each query, and the server ran it on GridDB. This approach is flexible, but it has some problems with time-series data. First, the model has to know GridDB's time-series syntax, such as the `GROUP BY RANGE` clause. Second, a query on raw readings can return hundreds of thousands of rows, which is far more than a model can read. Third, every analysis needs several queries, and the model has to write each of them correctly.

In this article, we take a different approach. Each tool performs one time-series task, such as downsampling the readings or comparing two periods. The tool builds the SQL query, checks the inputs, and returns a short table. Claude only has to decide which tool to call and with which parameters. As a result, every query follows a tested pattern, and the responses stay small.

## The Kelmarsh Wind Farm Dataset

We will use the [Kelmarsh wind farm dataset](https://doi.org/10.5281/zenodo.5841833), which Cubico Sustainable Investments released under a CC BY 4.0 license. Kelmarsh is a wind farm in the UK with six Senvion MM92 turbines, each with a rated power of 2,050 kW. The dataset contains SCADA data for each turbine, which are the readings that the turbine's control system records every 10 minutes. It also contains a status file for each turbine, which lists every stop and warning.

We will use the data for 2022. Download the following two files from the dataset page and save them in your project folder:

- `Kelmarsh_SCADA_2022_4457.zip` (486 MB). This file contains one data file and one status file for each turbine.
- `Kelmarsh_WT_static.csv`. This file contains the model, hub height, and location of each turbine.

Each data file has 303 columns. We will keep the following nine columns:

- **`wind_speed`.** The wind speed at the nacelle in m/s.
- **`power_kw`.** The average power of the turbine in kW.
- **`expected_power_kw`.** The power the turbine should produce at the measured wind speed, based on its power curve.
- **`energy_kwh`.** The energy the turbine exported in each 10-minute interval.
- **`lost_downtime_kwh`.** The energy lost while the turbine was down.
- **`lost_curtailment_kwh`.** The energy lost to curtailment, which happens when the turbine is told to limit its output.
- **`ambient_temp_c`.** The air temperature at the nacelle.
- **`gear_oil_temp_c`.** The temperature of the gearbox oil.
- **`rotor_rpm`.** The rotor speed in revolutions per minute.

## Project & Environment Setup

As in the previous article, we will use [FastMCP](https://gofastmcp.com/getting-started/welcome) to build the server and the `uv` package manager to manage its dependencies. If `uv` is not on your machine yet, this terminal command installs it.

```
pip install uv
```

Our project lives in a folder called `GridDB_TimeSeries_MCP_Server`. Create it, open it in your editor (we use VS Code), and initialize the project from the terminal:

```
uv init .
```

`uv` sets up a starter project that includes `README.md`, `main.py`, and `pyproject.toml`.

Then add the four libraries the server depends on:

```
uv add fastmcp python-dotenv pandas requests
```

The server reads your GridDB credentials from a `.env` file. Create it in the project folder with your username, password, and Web API URL:

```
azure_username=GridDB_USERNAME
azure_password=GridDB_PASSWORD
azure_base_url=GridDB_WEBAPI_URL
```

Finally, create two Python files: `load_data.py`, which loads the dataset into GridDB, and `griddb_tools.py`, which defines the tools of our MCP server. Your project folder should look like this:

```
GridDB_TimeSeries_MCP_Server/
├── .env
├── griddb_tools.py
├── Kelmarsh_SCADA_2022_4457.zip
├── Kelmarsh_WT_static.csv
├── load_data.py
├── main.py
├── pyproject.toml
└── README.md
```

## Loading the Turbine Data into GridDB

Before we create the tools, we need to load the turbine data into GridDB. We will use three types of containers:

- **`kelmarsh_turbines`.** A collection with one row per turbine, which holds the model, rated power, hub height, and location of each turbine.
- **`turbine_1` to `turbine_6`.** One time series container per turbine, with a reading every 10 minutes. A time series container uses the timestamp as its row key, which makes it a good fit for sensor readings.
- **`turbine_stops`.** A collection with every stop of every turbine, including its start time, end time, duration, alarm code, message, and category.

The following script reads the two files you downloaded and creates these containers with the GridDB Web API. The data files start with nine lines of notes before the column names, so we skip them with `skiprows=9`. We also keep only the stop events from the status files, since warnings and informational events are not needed to explain downtime. Add the following code to the `load_data.py` file:

```python
import os
import json
import base64
import zipfile

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

username = os.environ.get("azure_username")
password = os.environ.get("azure_password")
base_url = os.environ.get("azure_base_url")

credentials = f"{username}:{password}"
encoded_credentials = base64.b64encode(credentials.encode()).decode()
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Basic {encoded_credentials}",
    "User-Agent": "PostmanRuntime/7.29.0",
}

SCADA_ZIP = "Kelmarsh_SCADA_2022_4457.zip"
STATIC_CSV = "Kelmarsh_WT_static.csv"

# SCADA signals we keep, and the GridDB column names we store them under
SIGNALS = {
    "# Date and time": "ts",
    "Wind speed (m/s)": "wind_speed",
    "Power (kW)": "power_kw",
    "Potential power default PC (kW)": "expected_power_kw",
    "Energy Export (kWh)": "energy_kwh",
    "Lost Production to Downtime (kWh)": "lost_downtime_kwh",
    "Lost Production to Curtailment (Total) (kWh)": "lost_curtailment_kwh",
    "Nacelle ambient temperature (°C)": "ambient_temp_c",
    "Gear oil temperature (°C)": "gear_oil_temp_c",
    "Rotor speed (RPM)": "rotor_rpm",
}


def create_container(name, container_type, columns):
    payload = json.dumps({
        "container_name": name,
        "container_type": container_type,
        "rowkey": True,
        "columns": columns,
    })
    response = requests.post(f"{base_url}/containers", headers=headers, data=payload)
    print(f"{name} - Status Code: {response.status_code}")


def format_row(row):
    formatted = []
    for item in row:
        if pd.isna(item):
            formatted.append(None)
        elif isinstance(item, (int, float)):
            formatted.append(item)
        else:
            formatted.append(str(item))
    return formatted


def insert_rows(name, df, batch_size=10000):
    url = f"{base_url}/containers/{name}/rows"
    rows = [format_row(row) for row in df.values.tolist()]
    inserted = 0
    for i in range(0, len(rows), batch_size):
        response = requests.put(url, headers=headers, data=json.dumps(rows[i:i + batch_size]))
        if response.status_code != 200:
            print(f"Batch starting at {i} failed: {response.status_code} - {response.text}")
            break
        inserted += response.json().get("count", 0)
    print(f"{name}: inserted {inserted} / {len(rows)} rows")


def to_griddb_time(series):
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


# 1. Turbine details
static = pd.read_csv(STATIC_CSV, encoding="utf-8-sig")
turbines = pd.DataFrame({
    "turbine": range(1, len(static) + 1),
    "name": static["Title"],
    "model": static["Manufacturer"] + " " + static["Model"],
    "rated_power_kw": static["Rated power (kW)"].astype(float),
    "hub_height_m": static["Hub Height (m)"].astype(float),
    "rotor_diameter_m": static["Rotor Diameter (m)"].astype(float),
    "latitude": static["Latitude"],
    "longitude": static["Longitude"],
})
create_container("kelmarsh_turbines", "COLLECTION", [
    {"name": "turbine", "type": "LONG"},
    {"name": "name", "type": "STRING"},
    {"name": "model", "type": "STRING"},
    {"name": "rated_power_kw", "type": "DOUBLE"},
    {"name": "hub_height_m", "type": "DOUBLE"},
    {"name": "rotor_diameter_m", "type": "DOUBLE"},
    {"name": "latitude", "type": "DOUBLE"},
    {"name": "longitude", "type": "DOUBLE"},
])
insert_rows("kelmarsh_turbines", turbines)

# 2. One time series container per turbine, with a reading every 10 minutes
archive = zipfile.ZipFile(SCADA_ZIP)
stops = []
for turbine in turbines["turbine"]:
    data_file = [f for f in archive.namelist() if f.startswith(f"Turbine_Data_Kelmarsh_{turbine}_")][0]
    readings = pd.read_csv(archive.open(data_file), skiprows=9, usecols=list(SIGNALS))
    readings = readings.rename(columns=SIGNALS)[list(SIGNALS.values())]
    readings["ts"] = to_griddb_time(pd.to_datetime(readings["ts"]))

    columns = [{"name": "ts", "type": "TIMESTAMP"}]
    columns += [{"name": col, "type": "DOUBLE"} for col in readings.columns[1:]]
    create_container(f"turbine_{turbine}", "TIME_SERIES", columns)
    insert_rows(f"turbine_{turbine}", readings)

    # The status file lists every event; we keep the stops
    status_file = [f for f in archive.namelist() if f.startswith(f"Status_Kelmarsh_{turbine}_")][0]
    events = pd.read_csv(archive.open(status_file), skiprows=9, engine="python")
    events = events[events["Status"] == "Stop"].copy()
    events["turbine"] = turbine
    stops.append(events)

# 3. Stop events of all turbines in one collection
stops = pd.concat(stops, ignore_index=True)
start = pd.to_datetime(stops["Timestamp start"])
end = pd.to_datetime(stops["Timestamp end"])
stop_rows = pd.DataFrame({
    "stop_id": range(1, len(stops) + 1),
    "turbine": stops["turbine"].astype("int64"),
    "start_ts": to_griddb_time(start),
    "end_ts": to_griddb_time(end),
    "duration_hours": ((end - start).dt.total_seconds() / 3600).round(2),
    "code": stops["Code"].astype("int64"),
    "message": stops["Message"],
    "category": stops["IEC category"].fillna(""),
})
create_container("turbine_stops", "COLLECTION", [
    {"name": "stop_id", "type": "LONG"},
    {"name": "turbine", "type": "LONG"},
    {"name": "start_ts", "type": "TIMESTAMP"},
    {"name": "end_ts", "type": "TIMESTAMP"},
    {"name": "duration_hours", "type": "DOUBLE"},
    {"name": "code", "type": "LONG"},
    {"name": "message", "type": "STRING"},
    {"name": "category", "type": "STRING"},
])
insert_rows("turbine_stops", stop_rows)
```

Run the script from your project folder with the following command:

```
uv run load_data.py
```

The script prints a status code for each container it creates and the number of rows it inserts:

```
kelmarsh_turbines - Status Code: 201
kelmarsh_turbines: inserted 6 / 6 rows
turbine_1 - Status Code: 201
turbine_1: inserted 52560 / 52560 rows
...
turbine_6 - Status Code: 201
turbine_6: inserted 52560 / 52560 rows
turbine_stops - Status Code: 201
turbine_stops: inserted 919 / 919 rows
```

The `201` status codes confirm that the containers have been created successfully. Each turbine container now holds `52,560` readings, one for every 10 minutes of 2022, and the `turbine_stops` collection holds `919` stops.

## Creating Time-Series Tools

Our MCP server has six tools. As in the previous article, each tool is an `async` Python function in FastMCP. The docstring of each function describes what the tool does and what its parameters mean. FastMCP sends these descriptions to the MCP client, so Claude can decide which tool to use.

1. **list_turbines:** returns the details of the six turbines, the time range of their readings, and the columns you can analyze.
2. **energy_summary:** returns the energy, capacity factor, average wind speed, and lost production of every turbine for a period.
3. **downsample:** groups the 10-minute readings of one turbine into larger time buckets, such as daily averages.
4. **moving_average:** smooths the readings of one turbine with a moving average.
5. **compare_periods:** compares one column of one turbine between two periods.
6. **get_stop_events:** lists the stops of one turbine, or of all turbines, in a period.

All six tools live in `griddb_tools.py`. Start the file with the shared code below, which every tool uses:

```python
import os
import base64

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

username = os.environ.get("azure_username")
password = os.environ.get("azure_password")
base_url = os.environ.get("azure_base_url")

if not all([username, password, base_url]):
    raise RuntimeError("Missing env vars: azure_username/azure_password/azure_base_url")

credentials = f"{username}:{password}"
encoded_credentials = base64.b64encode(credentials.encode()).decode()
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Basic {encoded_credentials}",
    "User-Agent": "PostmanRuntime/7.29.0",
}

TURBINES = [1, 2, 3, 4, 5, 6]
COLUMNS = {
    "wind_speed": "wind speed at the nacelle (m/s)",
    "power_kw": "average active power (kW)",
    "expected_power_kw": "power the turbine should produce at the measured wind speed, from its power curve (kW)",
    "energy_kwh": "energy exported in each 10-minute interval (kWh)",
    "lost_downtime_kwh": "energy lost to downtime in each interval (kWh)",
    "lost_curtailment_kwh": "energy lost to curtailment in each interval (kWh)",
    "ambient_temp_c": "air temperature at the nacelle (degrees Celsius)",
    "gear_oil_temp_c": "gearbox oil temperature (degrees Celsius)",
    "rotor_rpm": "rotor speed (RPM)",
}
UNITS = ["MINUTE", "HOUR", "DAY"]
AGGREGATIONS = ["AVG", "MIN", "MAX", "SUM"]
MAX_BUCKETS = 1000


def run_sql(stmt):
    response = requests.post(f"{base_url}/sql", headers=headers,
                             json=[{"type": "sql-select", "stmt": stmt}])
    if response.status_code != 200:
        raise RuntimeError(f"GridDB returned {response.status_code}: {response.text}")
    result = response.json()[0]
    columns = [col["name"] for col in result["columns"]]
    return pd.DataFrame(result["results"], columns=columns)


def to_timestamp(value):
    # GridDB SQL expects time literals like TIMESTAMP('2022-02-01T00:00:00Z')
    return "TIMESTAMP('" + pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%SZ") + "')"


def short_time(series):
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d %H:%M")


def check_inputs(turbine=None, column=None, unit=None, aggregation=None):
    if turbine is not None and turbine not in TURBINES:
        raise ValueError(f"turbine must be one of {TURBINES}")
    if column is not None and column not in COLUMNS:
        raise ValueError(f"column must be one of {list(COLUMNS)}")
    if unit is not None and unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    if aggregation is not None and aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
```

The above code reads the GridDB credentials and defines a few helper functions. The `run_sql()` function sends a SQL query to the GridDB Web API and returns the result as a Pandas DataFrame. The `to_timestamp()` function converts a date such as `2022-02-01` into a GridDB `TIMESTAMP` literal. The `check_inputs()` function makes sure that the turbine number, column name, time unit, and aggregation are valid before they go into a query. The `MAX_BUCKETS` limit keeps the responses short enough for an AI model to read.

### List Turbines Tool

This tool returns the details of each turbine from the `kelmarsh_turbines` collection. It also counts the readings in each turbine container and returns the first and last timestamps. Claude can call this tool first to learn what data is available.

```python
async def list_turbines() -> str:
    """
    List the six Kelmarsh wind turbines with their model, rated power, hub height and location,
    the time range of their readings, and the columns you can analyze with the other tools.
    Call this tool first to learn what data is available.
    """

    try:
        turbines = run_sql("SELECT * FROM kelmarsh_turbines ORDER BY turbine")
        ranges = []
        for turbine in TURBINES:
            ranges.append(run_sql(f"SELECT COUNT(*) AS readings, MIN(ts) AS first_reading, "
                                  f"MAX(ts) AS last_reading FROM turbine_{turbine}"))
        ranges = pd.concat(ranges, ignore_index=True)
        ranges["first_reading"] = short_time(ranges["first_reading"])
        ranges["last_reading"] = short_time(ranges["last_reading"])
        table = pd.concat([turbines, ranges], axis=1)

        column_lines = "\n".join(f"- {name}: {meaning}" for name, meaning in COLUMNS.items())
        return (f"{table.to_string(index=False)}\n\n"
                f"Each turbine has one reading every 10 minutes. All times are UTC.\n"
                f"Columns:\n{column_lines}")

    except Exception as e:
        return f"Error: {e}"
```

### Energy Summary Tool

This tool compares the six turbines over one period. For each turbine, it sums the energy and the lost production, and it averages the wind speed. It also calculates the capacity factor. This is the energy a turbine produced, divided by the energy it would produce at its rated power for the whole period.

```python
async def energy_summary(start: str, end: str) -> str:
    """
    Compare the six turbines over one period. For each turbine, return the energy produced (MWh),
    the capacity factor (%), the average wind speed, and the energy lost to downtime and curtailment (MWh).
    Use this tool to rank the turbines or to find the weakest turbine in a period.

    Args:
        start (str): start of the period, for example 2022-01-01
        end (str): end of the period (not included), for example 2022-02-01
    """

    try:
        hours = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600
        rated = run_sql("SELECT turbine, rated_power_kw FROM kelmarsh_turbines")
        rated = dict(zip(rated["turbine"], rated["rated_power_kw"]))

        rows = []
        for turbine in TURBINES:
            result = run_sql(f"""
                SELECT SUM(energy_kwh) / 1000 AS energy_mwh,
                       AVG(wind_speed) AS avg_wind_speed,
                       SUM(lost_downtime_kwh) / 1000 AS lost_downtime_mwh,
                       SUM(lost_curtailment_kwh) / 1000 AS lost_curtailment_mwh
                FROM turbine_{turbine}
                WHERE ts >= {to_timestamp(start)} AND ts < {to_timestamp(end)}
            """)
            row = result.iloc[0].to_dict()
            row["turbine"] = turbine
            row["capacity_factor_pct"] = row["energy_mwh"] * 1000 / (rated[turbine] * hours) * 100
            rows.append(row)

        table = pd.DataFrame(rows)[["turbine", "energy_mwh", "capacity_factor_pct", "avg_wind_speed",
                                    "lost_downtime_mwh", "lost_curtailment_mwh"]]
        return f"Period: {start} to {end}\n{table.round(2).to_string(index=False)}"

    except Exception as e:
        return f"Error: {e}"
```

### Downsample Tool

This tool uses GridDB's `GROUP BY RANGE` clause to group the 10-minute readings into larger time buckets. For example, `EVERY(1, DAY)` returns one value per day, and `EVERY(6, HOUR)` returns one value every six hours. The `FILL(NULL)` option returns an empty value for buckets without readings, so the time axis has no gaps. Note that the alias in the `SELECT` clause must be different from the column name. Otherwise, GridDB returns a "Multiple column matched" error.

```python
async def downsample(turbine: int, column: str, start: str, end: str,
                     interval: int = 1, unit: str = "DAY", aggregation: str = "AVG") -> str:
    """
    Downsample the 10-minute readings of one turbine into larger time buckets, for example
    daily average power or hourly maximum wind speed. GridDB does the bucketing with its
    GROUP BY RANGE clause. Buckets without readings are returned as None.

    Args:
        turbine (int): turbine number from 1 to 6
        column (str): column to aggregate, for example power_kw or wind_speed (see list_turbines)
        start (str): start of the period, for example 2022-02-01
        end (str): end of the period (not included), for example 2022-03-01
        interval (int): bucket size, used together with unit, for example 6 with HOUR
        unit (str): MINUTE, HOUR or DAY
        aggregation (str): AVG, MIN, MAX or SUM
    """

    try:
        unit = unit.upper()
        aggregation = aggregation.upper()
        check_inputs(turbine, column, unit, aggregation)

        bucket = pd.Timedelta(**{unit.lower() + "s": interval})
        if (pd.Timestamp(end) - pd.Timestamp(start)) / bucket > MAX_BUCKETS:
            return f"Error: this request returns more than {MAX_BUCKETS} buckets. Use a larger interval or unit."

        # The alias must differ from the column name, or GridDB cannot tell them apart
        result = run_sql(f"""
            SELECT ts, {aggregation}({column}) AS value
            FROM turbine_{turbine}
            WHERE ts >= {to_timestamp(start)} AND ts < {to_timestamp(end)}
            GROUP BY RANGE(ts) EVERY({interval}, {unit}) FILL(NULL)
        """)
        result["ts"] = short_time(result["ts"])
        result["value"] = result["value"].round(2)
        return (f"Turbine {turbine}, {aggregation} of {column} every {interval} {unit} (UTC)\n"
                f"{result.to_string(index=False)}")

    except Exception as e:
        return f"Error: {e}"
```

### Moving Average Tool

This tool smooths the readings of one turbine, for example with a 7-day moving average of the daily power. GridDB first averages the readings for each hour or day with `GROUP BY RANGE`. However, GridDB Cloud SQL does not support window frames such as `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`. Therefore, the tool calculates the moving average on the daily or hourly values with the Pandas `rolling()` function.

```python
async def moving_average(turbine: int, column: str, start: str, end: str,
                         window: int = 7, unit: str = "DAY") -> str:
    """
    Smooth the readings of one turbine with a moving average, for example a 7-day moving
    average of daily power. GridDB first averages the readings for each HOUR or DAY with
    GROUP BY RANGE, and the tool then averages each value with the previous ones, using
    `window` values in total.

    Args:
        turbine (int): turbine number from 1 to 6
        column (str): column to smooth, for example power_kw or gear_oil_temp_c (see list_turbines)
        start (str): start of the period, for example 2022-01-01
        end (str): end of the period (not included), for example 2022-04-01
        window (int): number of hours or days in the moving average
        unit (str): HOUR or DAY
    """

    try:
        unit = unit.upper()
        check_inputs(turbine, column, unit)

        bucket = pd.Timedelta(**{unit.lower() + "s": 1})
        if (pd.Timestamp(end) - pd.Timestamp(start)) / bucket > MAX_BUCKETS:
            return f"Error: this request returns more than {MAX_BUCKETS} values. Use DAY or a shorter period."

        result = run_sql(f"""
            SELECT ts, AVG({column}) AS value
            FROM turbine_{turbine}
            WHERE ts >= {to_timestamp(start)} AND ts < {to_timestamp(end)}
            GROUP BY RANGE(ts) EVERY(1, {unit}) FILL(NULL)
        """)
        # GridDB Cloud SQL does not support window frames such as ROWS BETWEEN,
        # so we compute the rolling mean on the bucketed values in pandas
        result["moving_avg"] = result["value"].rolling(window, min_periods=1).mean()
        result["ts"] = short_time(result["ts"])
        return (f"Turbine {turbine}, {column}: average per {unit} and {window}-{unit} moving average (UTC)\n"
                f"{result.round(2).to_string(index=False)}")

    except Exception as e:
        return f"Error: {e}"
```

### Compare Periods Tool

This tool compares one column of one turbine between two periods. It runs the same SQL query for both periods and returns the average, minimum, maximum, total, and number of readings. It also returns the change in the average from the first period to the second.

```python
async def compare_periods(turbine: int, column: str, first_start: str, first_end: str,
                          second_start: str, second_end: str) -> str:
    """
    Compare one column of one turbine between two periods, for example power in February
    and in August. Returns the average, minimum, maximum and total of each period, the number
    of readings, and the change in the average from the first period to the second. The total
    is only meaningful for the energy columns, such as energy_kwh.

    Args:
        turbine (int): turbine number from 1 to 6
        column (str): column to compare, for example power_kw (see list_turbines)
        first_start (str): start of the first period, for example 2022-02-01
        first_end (str): end of the first period (not included), for example 2022-03-01
        second_start (str): start of the second period, for example 2022-08-01
        second_end (str): end of the second period (not included), for example 2022-09-01
    """

    try:
        check_inputs(turbine, column)

        rows = []
        for label, start, end in [("first", first_start, first_end), ("second", second_start, second_end)]:
            result = run_sql(f"""
                SELECT AVG({column}) AS average, MIN({column}) AS minimum,
                       MAX({column}) AS maximum, SUM({column}) AS total,
                       COUNT({column}) AS readings
                FROM turbine_{turbine}
                WHERE ts >= {to_timestamp(start)} AND ts < {to_timestamp(end)}
            """)
            row = result.iloc[0].to_dict()
            row["period"] = f"{label}: {start} to {end}"
            rows.append(row)

        table = pd.DataFrame(rows)[["period", "average", "minimum", "maximum", "total", "readings"]]
        table["readings"] = table["readings"].astype(int)
        change = table.loc[1, "average"] - table.loc[0, "average"]
        change_text = f"{change:.2f}"
        if table.loc[0, "average"] != 0:
            change_text += f" ({change / table.loc[0, 'average'] * 100:.1f}%)"
        return (f"Turbine {turbine}, {column}\n{table.round(2).to_string(index=False)}\n"
                f"Change in the average: {change_text}")

    except Exception as e:
        return f"Error: {e}"
```

### Get Stop Events Tool

This tool lists the stops that overlap a period, with the longest stops first. A turbine number of 0 returns the stops of all turbines, which helps Claude find events that affected the whole wind farm.

```python
async def get_stop_events(start: str, end: str, turbine: int = 0, min_hours: float = 1.0) -> str:
    """
    List the stops of one turbine, or of all turbines when turbine is 0, that overlap a period.
    Each stop has its start and end time, duration, alarm code, message, and category
    (for example Forced outage or Scheduled Maintenance). The longest stops come first.
    Use this tool to explain downtime or lost production.

    Args:
        start (str): start of the period, for example 2022-02-01
        end (str): end of the period (not included), for example 2022-03-01
        turbine (int): turbine number from 1 to 6, or 0 for all turbines
        min_hours (float): only return stops that lasted at least this many hours
    """

    try:
        turbine_filter = ""
        if turbine != 0:
            check_inputs(turbine)
            turbine_filter = f"AND turbine = {turbine}"

        result = run_sql(f"""
            SELECT turbine, start_ts, end_ts, duration_hours, code, message, category
            FROM turbine_stops
            WHERE start_ts < {to_timestamp(end)} AND end_ts > {to_timestamp(start)}
              AND duration_hours >= {float(min_hours)} {turbine_filter}
            ORDER BY duration_hours DESC
            LIMIT 50
        """)
        if result.empty:
            return "No stops found for this period."
        result["start_ts"] = short_time(result["start_ts"])
        result["end_ts"] = short_time(result["end_ts"])
        return result.to_string(index=False)

    except Exception as e:
        return f"Error: {e}"
```

## Creating the GridDB MCP Server

With the tools written, the server itself takes only a few lines. Put this code in `main.py`:

```python
from fastmcp import FastMCP
from griddb_tools import (
    list_turbines,
    energy_summary,
    downsample,
    moving_average,
    compare_periods,
    get_stop_events,
)

mcp = FastMCP(
    name="GridDB Time Series MCP Server",
    instructions="Tools for analyzing the 2022 SCADA readings of the six Kelmarsh wind turbines "
                 "stored in GridDB Cloud. Readings are every 10 minutes and all times are UTC.",
)

# Register imported functions as tools
mcp.tool()(list_turbines)
mcp.tool()(energy_summary)
mcp.tool()(downsample)
mcp.tool()(moving_average)
mcp.tool()(compare_periods)
mcp.tool()(get_stop_events)

if __name__ == "__main__":
    mcp.run()
```

Here we create a server called `GridDB Time Series MCP Server` and register the six tools with the `mcp.tool()` decorator. The `instructions` parameter tells the MCP client what data the server works with.

Execute the following command in your terminal to test your MCP server with the MCP Inspector:

```
uv run fastmcp dev inspector main.py
```

Note that newer versions of FastMCP use `fastmcp dev inspector` instead of `fastmcp dev`. A new browser tab opens. Click the `Connect` button in the left sidebar, then click `Tools` in the top menu and click `List Tools`. The six tools should appear in the list:

<img src="images\img1-mcp-inspector-tools.png">

## Connecting the MCP Server to Claude Desktop

We will use Claude Desktop as the MCP client. Run the following command in your project folder to add the MCP server to Claude Desktop:

```
uv run fastmcp install claude-desktop main.py --name "GridDB Time Series" --project . --env-file .env
```

The `--project` option tells `uv` to run the server with the libraries of your project. The `--env-file` option copies the GridDB credentials from your `.env` file into the Claude Desktop configuration. The server needs these credentials to connect to GridDB when Claude Desktop starts it. Once the command finishes, restart Claude Desktop. Then go to `Settings -> Developer`. You should see `GridDB Time Series` in the list of MCP servers.

<img src="images\img2-claude-desktop-mcp-server.png">

Click the `Edit Config` button to open the `claude_desktop_config.json` file. Your configuration should look like this. If Claude Desktop cannot start the server, replace `uv` in the `command` attribute with the full path to your `uv` installation.

```
"GridDB Time Series": {
  "command": "uv",
  "args": [
    "run",
    "--project",
    "/xxxx/xxxx/GridDB_TimeSeries_MCP_Server",
    "--with",
    "fastmcp",
    "fastmcp",
    "run",
    "/xxxx/xxxx/GridDB_TimeSeries_MCP_Server/main.py"
  ],
  "env": {
    "azure_username": "GridDB_USERNAME",
    "azure_password": "GridDB_PASSWORD",
    "azure_base_url": "GridDB_WEBAPI_URL"
  }
}
```

## Testing the MCP Server

Let's ask Claude some questions about the wind farm and see how it uses our tools. We start a fresh Claude Desktop chat for every prompt below.

### Ranking the Turbines

**Prompt:** Which Kelmarsh turbine produced the most energy in 2022, and which one produced the least? Why did the weakest turbine produce less?

<img src="images\img3-test-turbine-ranking.png">

Claude calls the `list_turbines`, `energy_summary`, and `get_stop_events` tools on its own. Turbine 2 produced the most energy in 2022, `5,651` MWh with a capacity factor of `31.5%`. Turbine 6 produced the least, `4,131` MWh, which is about 27% less. Claude explains that turbine 6 mainly got less wind. Its average wind speed was `5.54` m/s against `6.34` m/s for turbine 2. It is also one of the two turbines with a lower hub height, `68.5` m instead of `78.5` m.

Claude then checks the stop events and finds that downtime was only a secondary factor. Turbine 6 lost `203` MWh to downtime, mostly in two pitch system outages in March and May. Even with this energy added back, it would produce about `4,330` MWh and still be the weakest turbine. Turbine 4 lost much more energy to downtime, `929` MWh, but still produced more than turbine 6 because it had better wind.

### Finding the Cause of Low Output

**Prompt:** Turbine 4 produced much less energy than the other turbines in February 2022. Can you find out why?

<img src="images\img4-test-turbine-4-february.png">

The output shows that Claude uses the `energy_summary`, `get_stop_events`, and `downsample` tools. It finds that turbine 4 was down for almost all of February. A frequency converter error stopped the turbine at 22:56 on February 8. On February 11, a manual stop for maintenance started and lasted about `674` hours, until March 11. With the `downsample` tool, Claude also shows that the turbine produced no power from February 9 until the end of the month. In February, turbine 4 produced only `258` MWh, even though it had the highest average wind speed of all six turbines, `9.50` m/s. If we add back the `646` MWh it lost to downtime, it would have produced about `900` MWh, close to the best turbines.

### Plotting a Moving Average

**Prompt:** Plot the daily average power of turbine 4 from January to April 2022, together with a 7-day moving average.

<img src="images\img5-test-moving-average-chart.png">

Claude calls the `moving_average` tool, which returns both the daily averages and the 7-day moving average, and draws the chart directly in the chat. The chart shows the month-long outage clearly. Turbine 4 produced no power from February 9 to March 10, and its daily average stayed between about -1 and -2 kW. This is the small amount of power the turbine draws from the grid while it is idle. Output came back on March 11, at about `1,200` kW. Outside this gap, the power followed the wind, with daily averages of up to about `1,880` kW in early April.

### Comparing Two Periods

**Prompt:** Compare the power output of turbine 1 in February and August 2022. How much of the difference comes from the wind?

<img src="images\img6-test-february-vs-august.png">

You can see that Claude calls the `list_turbines` tool and then the `compare_periods` tool seven times. It compares the wind speed, the actual and expected power, the energy, the lost production, and the air temperature of the two months. The average power of turbine 1 dropped by `1,023` kW, from `1,316` kW in February to `293` kW in August. In the same months, the average wind speed dropped from `9.03` m/s to `4.63` m/s. Claude then uses the expected power from the power curve, which dropped by `940` kW, to show that the lower wind explains about 92% of the drop. Claude links the remaining 8% to air density. February averaged `7.7` degrees Celsius and August `20.6` degrees. This makes the February air about 4.6% denser, so the turbine got more energy from the same wind. In other words, almost the whole difference comes from the weather.

### Finding Major Turbine Failures

**Prompt:** Are there any major turbine failures?

<img src="images\img7-test-major-turbine-failures.png">

This prompt does not name a turbine or a date, so Claude has to find the failures on its own. Claude calls the `list_turbines` tool first, which shows that the readings cover 2022. It then calls the `get_stop_events` tool and finds four forced outages that lasted more than a day.

The longest outage was the turbine 4 failure we saw in the second test. A frequency converter error stopped the turbine on February 8. Thirty minutes after the fault ended, a manual stop on site started and lasted `674` hours, until March 11. Turbine 6 had two pitch system faults, one in March for `221` hours and one in May for `177` hours. Turbine 2 had a frequency converter fault in November, followed by a manual stop of `165` hours.

Claude also finds the anemometer icing that stopped all six turbines from December 11 to December 15. Turbine 4 stayed down until December 17. Claude lists the icing and a `49`-hour grid loss on turbine 1 as large stops, but not as failures. This matches the categories in the `turbine_stops` collection. The icing is marked as `Out of Environmental Specification` and the grid loss as `Out of Electrical Specification`, while the four failures are marked as `Forced outage`.

## Conclusion

In this article, we used FastMCP to build an MCP server that gives Claude time-series analysis tools for GridDB. We loaded a year of 10-minute readings from six wind turbines into GridDB time series containers. We then created six tools that downsample readings, calculate moving averages, compare periods, summarize energy, and list stop events. Each tool builds its own SQL query with GridDB time-series features such as `GROUP BY RANGE`. Therefore, Claude only has to choose the right tool and its parameters.

From here, you could add tools for more time-series tasks, such as finding anomalies or comparing a turbine with its power curve. You can also load data from more years, or connect the same server to other MCP clients.

You can browse the server code on GitHub, in my [GridDB Blogs repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Building%20a%20GridDB%20MCP%20Server%20for%20Time-Series%20Analysis%20with%20Claude). If you run into a GridDB problem, ask about it on Stack Overflow and add the `griddb` tag to your question.
