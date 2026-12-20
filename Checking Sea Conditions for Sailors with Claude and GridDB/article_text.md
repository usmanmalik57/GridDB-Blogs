Sailors with small boats read the wind and the waves before they leave the harbor. The US [National Oceanic and Atmospheric Administration](https://www.noaa.gov/) (NOAA) keeps a network of buoys along the coasts. They measure the wind, the gusts, the wave height and the water temperature several times an hour, and NOAA's [National Data Buoy Center](https://www.ndbc.noaa.gov/) (NDBC) publishes every reading online. The numbers are free, but a table of readings leaves the decision to you. You have to compare the values with safe limits, look at the gusts and the wave period, and see if the weather is improving or getting worse. The National Weather Service (NWS) uses fixed limits for its [small craft advisories](https://www.weather.gov/marine/cwd), and these limits change from one region to the next.

[Claude](https://platform.claude.com/docs/en/models/overview), the AI model from [Anthropic](https://www.anthropic.com/), can read the last hours of buoy readings and describe the conditions in a few plain sentences, the way an experienced sailor would explain them to a friend on the dock. [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) suits the readings well, because its time series containers store values in time order and its SQL can average them by the hour.

In this tutorial, we build morning briefings for sailors with Claude and GridDB. We download the 2025 readings of three NOAA buoys near Boston, Tampa and Santa Monica, store them in GridDB Cloud with one time series container per buoy, and use SQL to turn the 10-minute readings into hourly values. Claude then reads the 12 hours before 7 a.m. at each buoy and decides between "go", "caution" and "stay in port". We send all 1,095 mornings of the year as a single request to the Message Batches API, store the briefings in GridDB, and compare Claude's decisions with the small craft advisory limits of each region.


**Prerequisites**:
Here is what you need before you start:

* A GridDB Cloud instance. Microsoft lists GridDB Cloud in its [Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo), and a free plan is enough for the roughly 160,000 rows of this tutorial. To subscribe, follow the [Azure Marketplace walkthrough](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/). The [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) then shows where to create a database user and how to allow your IP address.
* An Anthropic API key. You can make one on the API keys page of the [Claude Console](https://platform.claude.com/). Writing the 1,095 briefings of this tutorial cost us `$2.26` with the batch discount.
* Java and the GridDB JDBC driver. The driver is a set of jar files that you download from the GridDB Cloud dashboard, and we use it for every SQL query in this tutorial.

We use the GridDB Web API to create the containers and write the rows, and JDBC to run SQL on them.

Note: You can download the notebook and the buoy files of this tutorial from my [GridDB articles repository on GitHub](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Checking%20Sea%20Conditions%20for%20Sailors%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

Apart from pandas, NumPy and Matplotlib, this tutorial depends on four more packages. `anthropic` is the Python client for the Claude API. `JPype1` and `jaydebeapi` give Python access to the GridDB JDBC driver, and `python-dotenv` keeps the GridDB and Anthropic credentials in a `.env` file outside the code.

```
!pip install -q python-dotenv
!pip install -q anthropic
!pip install -q JPype1
!pip install -q jaydebeapi
```

Next, we import the modules and read the `.env` file.

```python
import os
import glob
import json
import time
import base64
import urllib.parse

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

import jpype
import jaydebeapi
import anthropic

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Downloading a Year of Buoy Readings from NOAA

NDBC keeps one file of [historical standard meteorological data](https://www.ndbc.noaa.gov/historical_data.shtml) per buoy and year. We use three buoys, one in each of the three coastal regions of the National Weather Service:

* [Buoy 44013](https://www.ndbc.noaa.gov/station_page.php?station=44013), 16 nautical miles east of Boston, in the Eastern Region.
* [Buoy 42036](https://www.ndbc.noaa.gov/station_page.php?station=42036), 106 nautical miles west-northwest of Tampa in the Gulf, in the Southern Region.
* [Buoy 46025](https://www.ndbc.noaa.gov/station_page.php?station=46025), 33 nautical miles west-southwest of Santa Monica, in the Western Region.

Each region has its own small craft advisory limits. In the Eastern Region an advisory starts at a sustained wind of 25 knots or at seas of 5 to 7 feet, depending on the area, and we use the lower value of 5 feet. The Southern Region uses 20 knots or seas of 7 feet, and the Western Region uses 21 knots or waves above 10 feet. We leave out details such as frequent gusts or the two-hour duration of the Southern Region, so our check is a simplified version of these rules. The `BUOYS` dictionary in the next script keeps these limits for each buoy, along with the hour of the morning briefing in UTC. We write the briefing at 7 a.m. local standard time, which is 12:00 UTC on the East Coast and in Florida and 15:00 UTC in California.

The script downloads the three files into an `ndbc_2025` folder, skips the two header lines, and prints the opening rows of the Boston file.

```python
BUOYS = {
    "44013": {"name": "Boston", "place": "16 nautical miles east of Boston, Massachusetts",
              "region": "Eastern", "wind_limit_kt": 25, "wave_limit_ft": 5, "briefing_hour_utc": 12},
    "42036": {"name": "Tampa", "place": "106 nautical miles west-northwest of Tampa, Florida",
              "region": "Southern", "wind_limit_kt": 20, "wave_limit_ft": 7, "briefing_hour_utc": 12},
    "46025": {"name": "Santa Monica", "place": "33 nautical miles west-southwest of Santa Monica, California",
              "region": "Western", "wind_limit_kt": 21, "wave_limit_ft": 10, "briefing_hour_utc": 15},
}

NAMES = ["YY", "MM", "DD", "hh", "mm", "WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD",
         "PRES", "ATMP", "WTMP", "DEWP", "VIS", "TIDE"]

os.makedirs("ndbc_2025", exist_ok=True)
raw = {}
for buoy_id in BUOYS:
    path = f"ndbc_2025/{buoy_id}h2025.txt.gz"
    if not os.path.exists(path):
        url = f"https://www.ndbc.noaa.gov/data/historical/stdmet/{buoy_id}h2025.txt.gz"
        with open(path, "wb") as f:
            f.write(requests.get(url).content)
    # The first two lines of each file hold the column names and the units
    raw[buoy_id] = pd.read_csv(path, sep=r"\s+", skiprows=2, header=None, names=NAMES)
    print(f"{buoy_id} ({BUOYS[buoy_id]['name']}): {raw[buoy_id].shape}")

raw["44013"].head()
```

**Output:**

<img src="images\img1-buoy-readings.png">

Each file holds about 52,500 rows, one reading every 10 minutes. `WSPD` is the wind speed and `GST` the strongest gust in meters per second, `WVHT` is the significant wave height in meters (the average height of the highest third of the waves), `DPD` is the period of the dominant waves in seconds, `PRES` is the air pressure and `WTMP` the water temperature. A value of `99.00` means that the sensor gave no reading. The wave height has this value in two of every three rows, because the buoys measure the waves every 30 minutes.

The following script turns the missing-value codes into `NaN`, builds a timestamp from the date columns and converts the wind to knots and the waves to feet, the units of the advisory limits. We keep only the columns that matter for a briefing.

```python
def clean(df):
    # NDBC writes 99, 999 or 9999 when a sensor gave no reading
    missing_codes = {"WSPD": 99.0, "GST": 99.0, "WVHT": 99.0, "DPD": 99.0, "PRES": 9999.0, "WTMP": 999.0}
    df = df.copy()
    for column, code in missing_codes.items():
        df[column] = df[column].where(df[column] != code)
    return pd.DataFrame({
        "obs_time": pd.to_datetime(dict(year=df["YY"], month=df["MM"], day=df["DD"],
                                        hour=df["hh"], minute=df["mm"])),
        # Wind comes in meters per second and waves in meters. The NWS limits use knots and feet.
        "wind_kt": (df["WSPD"] * 1.94384).round(1),
        "gust_kt": (df["GST"] * 1.94384).round(1),
        "wave_ft": (df["WVHT"] * 3.28084).round(1),
        "wave_period_s": df["DPD"],
        "pressure_hpa": df["PRES"],
        "water_temp_c": df["WTMP"],
    })

readings = {buoy_id: clean(df) for buoy_id, df in raw.items()}
for buoy_id, df in readings.items():
    print(f"{buoy_id}: {len(df)} readings from {df['obs_time'].min()} to {df['obs_time'].max()} | "
          f"with a wave height: {df['wave_ft'].notna().mean():.0%} | "
          f"strongest gust: {df['gust_kt'].max()} kt | highest waves: {df['wave_ft'].max()} ft")
```

**Output:**

```
44013: 52547 readings from 2025-01-01 00:00:00 to 2025-12-31 23:50:00 | with a wave height: 33% | strongest gust: 49.0 kt | highest waves: 16.0 ft
42036: 52462 readings from 2025-01-01 00:00:00 to 2025-12-31 23:50:00 | with a wave height: 33% | strongest gust: 53.3 kt | highest waves: 13.5 ft
46025: 52547 readings from 2025-01-01 00:00:00 to 2025-12-31 23:50:00 | with a wave height: 33% | strongest gust: 42.6 kt | highest waves: 10.5 ft
```

All three files cover the whole of 2025. The wave height is present in `33%` of the rows, which matches one measurement every 30 minutes. The strongest gust of the year was `53.3` knots at the Tampa buoy, and the highest waves were `16.0` feet off Boston.


## Storing the Buoy Readings in GridDB

The readings go into GridDB Cloud through its Web API in three steps.

### Creating a GridDB Connection

The script below reads the GridDB Cloud credentials from the environment, builds the Basic authentication header and calls the `checkConnection` endpoint.

```python
username = os.environ.get("azure_username")
password = os.environ.get("azure_password")
base_url = os.environ.get("azure_base_url")

url = f"{base_url}/checkConnection"

credentials = f"{username}:{password}"
encoded_credentials = base64.b64encode(credentials.encode()).decode()

headers = {
    'Content-Type': 'application/json',
    'Authorization': f'Basic {encoded_credentials}',
    'User-Agent': 'PostmanRuntime/7.29.0'
}

response = requests.get(url, headers=headers)

print(response.status_code)
```

**Output:**

```
200
```

The status code `200` means that the credentials work and GridDB Cloud accepts requests from your IP address.

### Creating the Containers

We create one time series container per buoy, named `buoy_44013`, `buoy_42036` and `buoy_46025`. In a time series container the row key is a timestamp, here `obs_time`, so GridDB keeps the readings of each buoy in time order. The fourth container, `sea_briefings`, is a collection that will hold one row per buoy and morning with Claude's decision and briefing.

```python
reading_columns = [
    {"name": "obs_time", "type": "TIMESTAMP"},
    {"name": "wind_kt", "type": "DOUBLE"},
    {"name": "gust_kt", "type": "DOUBLE"},
    {"name": "wave_ft", "type": "DOUBLE"},
    {"name": "wave_period_s", "type": "DOUBLE"},
    {"name": "pressure_hpa", "type": "DOUBLE"},
    {"name": "water_temp_c", "type": "DOUBLE"},
]

# One time series container per buoy, with the reading time as the row key
containers = {f"buoy_{buoy_id}": ("TIME_SERIES", True, reading_columns) for buoy_id in BUOYS}

# One row per buoy and morning, filled with Claude's briefing later
containers["sea_briefings"] = ("COLLECTION", False, [
    {"name": "buoy_id", "type": "STRING"},
    {"name": "briefing_time", "type": "TIMESTAMP"},
    {"name": "max_wind_kt", "type": "DOUBLE"},
    {"name": "max_gust_kt", "type": "DOUBLE"},
    {"name": "max_wave_ft", "type": "DOUBLE"},
    {"name": "nws_limits", "type": "STRING"},
    {"name": "decision", "type": "STRING"},
    {"name": "briefing", "type": "STRING"},
    {"name": "input_tokens", "type": "LONG"},
    {"name": "output_tokens", "type": "LONG"},
])

url = f"{base_url}/containers"
for name, (container_type, rowkey, columns) in containers.items():
    payload = json.dumps({
        "container_name": name,
        "container_type": container_type,
        "rowkey": rowkey,
        "columns": columns
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{name} ({container_type}) - Status Code: {response.status_code}")
```

**Output:**

```
buoy_44013 (TIME_SERIES) - Status Code: 201
buoy_42036 (TIME_SERIES) - Status Code: 201
buoy_46025 (TIME_SERIES) - Status Code: 201
sea_briefings (COLLECTION) - Status Code: 201
```

Each container returned `201`, which tells us that GridDB created it.

### Inserting the Readings

The next script turns the timestamps into the ISO 8601 text that the Web API expects, replaces `NaN` with `None` so that missing values become `NULL`, and sends the rows in batches of 10,000.

```python
def to_griddb_time(series):
    # GridDB reads a TIMESTAMP from an ISO 8601 string that ends in Z
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

def format_row(row):
    formatted = []
    for item in row:
        if isinstance(item, np.generic):
            item = item.item()
        if item is None or (isinstance(item, float) and np.isnan(item)):
            formatted.append(None)
        elif isinstance(item, (int, float)):
            formatted.append(item)
        else:
            formatted.append(str(item))
    return formatted

def insert_rows(container_name, df, batch_size=10000):
    url = f"{base_url}/containers/{container_name}/rows"
    rows = [format_row(row) for row in df.astype(object).values.tolist()]
    inserted = 0
    for i in range(0, len(rows), batch_size):
        response = requests.put(url, headers=headers, data=json.dumps(rows[i:i + batch_size]))
        if response.status_code != 200:
            print(f"Rows {i} onward failed: {response.status_code} - {response.text}")
            break
        inserted += response.json().get("count", 0)
    print(f"{container_name}: inserted {inserted} / {len(rows)} rows")

for buoy_id, df in readings.items():
    upload = df.copy()
    upload["obs_time"] = to_griddb_time(upload["obs_time"])
    insert_rows(f"buoy_{buoy_id}", upload)
```

**Output:**

```
buoy_44013: inserted 52547 / 52547 rows
buoy_42036: inserted 52462 / 52462 rows
buoy_46025: inserted 52547 / 52547 rows
```

GridDB stored every row: `52,547` readings for Boston and Santa Monica and `52,462` for Tampa.


## Reading the Conditions with SQL

All queries from this point use SQL over the JDBC driver of GridDB.

### Opening the JDBC Connection

The following script launches a JVM that loads the jar files of the driver, connects to the GridDB Cloud cluster and defines `sql_df()`, a helper that turns the result of a query into a pandas DataFrame. To check the stored data, it counts the readings in each container and finds the strongest wind, the strongest gust and the highest waves with one `UNION ALL` query.

```python
# The GridDB JDBC driver is a set of jar files from the GridDB Cloud dashboard.
# The two call-logging jars need an extra logging library, so we leave them out.
jars = [j for j in glob.glob(os.path.join("jars", "*.jar")) if "call-logging" not in j]

cluster = os.environ.get("azure_cluster_name")
database = os.environ.get("azure_database")
provider = os.environ.get("azure_provider_url")

if not jpype.isJVMStarted():
    jpype.startJVM(jpype.getDefaultJVMPath(), "-Duser.timezone=UTC", classpath=jars)

encoded_provider = urllib.parse.quote(provider, safe="")
jdbc_url = (
    f"jdbc:gs:///{cluster}/{database}"
    f"?notificationProvider={encoded_provider}"
    f"&connectionRoute=PUBLIC&sslMode=PREFERRED"
)

conn = jaydebeapi.connect(
    "com.toshiba.mwcloud.gs.sql.Driver",
    jdbc_url,
    [username, password],
    jars,
)

def sql_df(sql):
    cur = conn.cursor()
    cur.execute(sql)
    cols = [str(d[0]) for d in cur.description]
    data = [[(None if v is None else v if isinstance(v, (int, float)) else str(v))
             for v in row] for row in cur.fetchall()]
    cur.close()
    return pd.DataFrame(data, columns=cols)

overview = sql_df(" UNION ALL ".join(
    f"SELECT '{buoy_id}' AS buoy_id, COUNT(*) AS readings, MAX(wind_kt) AS strongest_wind_kt, "
    f"MAX(gust_kt) AS strongest_gust_kt, MAX(wave_ft) AS highest_wave_ft FROM buoy_{buoy_id}"
    for buoy_id in BUOYS
))
print(overview.to_string(index=False))
```

**Output:**

```
buoy_id  readings  strongest_wind_kt  strongest_gust_kt  highest_wave_ft
  42036     52462               31.1               53.3             13.5
  46025     52547               32.3               42.6             10.5
  44013     52547               36.2               49.0             16.0
```

The counts match the inserted rows. The strongest wind reading of the year was `36.2` knots at the Boston buoy, which is gale force (34 knots or more).

### Averaging the Readings by Hour

Six readings an hour are more detail than a briefing needs, so we let GridDB average them by the hour. The [`GROUP BY RANGE`](https://www.toshiba-sol.co.jp/en/pro/griddb/docs-en/v5_7/GridDB_SQL_Reference.html#group-by-range) clause splits a time range into slots of equal length, here one hour, and runs the aggregate functions on the readings of each slot. GridDB needs a start and an end time in `WHERE` for this clause. For each hour we take the average wind, the strongest gust, the highest wave, and the average wave period, pressure and water temperature.

The `morning_window()` function returns the 12 hours before the briefing time of a buoy. To test both functions, we read the night before 7 a.m. on December 30, 2025 at the Boston buoy.

```python
def hourly_readings(buoy_id, start, end):
    # GROUP BY RANGE cuts the time range into one-hour slots and aggregates the readings of each slot
    hours = sql_df(f"""
        SELECT obs_time,
               ROUND(AVG(wind_kt), 1) AS avg_wind_kt,
               ROUND(MAX(gust_kt), 1) AS max_gust_kt,
               ROUND(MAX(wave_ft), 1) AS max_wave_ft,
               ROUND(AVG(wave_period_s), 1) AS avg_period_s,
               ROUND(AVG(pressure_hpa), 1) AS avg_pressure_hpa,
               ROUND(AVG(water_temp_c), 1) AS avg_water_temp_c
        FROM buoy_{buoy_id}
        WHERE obs_time >= TIMESTAMP('{start:%Y-%m-%dT%H:%M:%SZ}')
          AND obs_time < TIMESTAMP('{end:%Y-%m-%dT%H:%M:%SZ}')
        GROUP BY RANGE(obs_time) EVERY(1, HOUR)
    """)
    hours["obs_time"] = pd.to_datetime(hours["obs_time"])
    return hours

def morning_window(buoy_id, day):
    # The briefing is written at 7 a.m. local standard time and covers the 12 hours before it
    end = pd.Timestamp(day) + pd.Timedelta(hours=BUOYS[buoy_id]["briefing_hour_utc"])
    return end - pd.Timedelta(hours=12), end

start, end = morning_window("44013", "2025-12-30")
test_hours = hourly_readings("44013", start, end)
test_hours
```

**Output:**

<img src="images\img2-hourly-readings.png">

The 12 rows show the wind building through the night. The hourly average passed the 25-knot limit at 03:00 UTC and reached `32.9` knots at 10:00, with gusts of up to `49.0` knots. The waves grew from `2.3` to `7.8` feet, while the pressure rose from `987.7` to `995.4` hPa and the water stayed at `6.7` °C.


## Asking Claude for a Morning Briefing

Claude gets the 12 hourly rows of a buoy, together with the location of the buoy and the advisory limits of its region, and returns a decision and a short briefing.

### Writing the Instructions

The system prompt describes the reader of the briefing: someone with a boat under about 25 feet. It defines the three decisions and asks Claude to use the advisory limits as the main guide, while also looking at gusts, short wave periods, cold water and the trend of the wind and the waves. With [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), the JSON schema in `BRIEFING_SCHEMA` makes Claude reply with a `decision` from the three allowed values and a `briefing` text.

The `briefing_request()` function builds the request parameters for one morning. We return them as a dictionary because the same dictionary works for a single call with `client.messages.create()` and as one entry of a batch. `read_answer()` takes the JSON text out of the reply, and `above_limits()` is our simple rule: a morning is above the limits if any hourly average wind or any wave height of the 12 hours reached the limit of the region.

We use the Claude Sonnet 5.5 model for the briefings. Any other Claude model works with the same code if you change the `model` value.

```python
SYSTEM_PROMPT = """You write short morning briefings for people who take small boats out (under about 25 feet).
You get the last 12 hours of hourly readings from one NOAA buoy. Wind is in knots, waves are the significant wave height in feet.
Decide one of: "go" (conditions are fine), "caution" (only for experienced crews, conditions are close to the limits or getting worse), or "stay in port".
Use the National Weather Service small craft advisory limits of the buoy's region as your main guide, and also consider gusts, short wave periods, cold water and whether the wind and waves are rising or falling.
Keep the briefing to two or three plain sentences."""

BRIEFING_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "briefing"],
    "properties": {
        "decision": {"type": "string", "enum": ["go", "caution", "stay in port"]},
        "briefing": {"type": "string"},
    },
}

client = anthropic.Anthropic(max_retries=5)

def briefing_request(buoy_id, end, hours):
    buoy = BUOYS[buoy_id]
    text = (
        f"Buoy {buoy_id}, {buoy['place']}. National Weather Service region: {buoy['region']} "
        f"(small craft advisory: sustained wind of {buoy['wind_limit_kt']} knots or more, "
        f"or waves of {buoy['wave_limit_ft']} feet or more).\n"
        f"Briefing time: {end:%Y-%m-%d %H:%M} UTC. Hourly readings:\n"
        + hours.to_string(index=False, na_rep="n/a")
    )
    return {
        "model": "claude-sonnet-5-5",
        "max_tokens": 3000,
        "system": SYSTEM_PROMPT,
        "output_config": {"format": {"type": "json_schema", "schema": BRIEFING_SCHEMA}},
        "messages": [{"role": "user", "content": text}],
    }

def read_answer(message):
    # The JSON answer is in the last text block of the reply
    return json.loads([block.text for block in message.content if block.type == "text"][-1])

def above_limits(buoy_id, hours):
    buoy = BUOYS[buoy_id]
    return bool(hours["avg_wind_kt"].max() >= buoy["wind_limit_kt"]
                or hours["max_wave_ft"].max() >= buoy["wave_limit_ft"])
```

### Testing One Morning

Before we send the whole year, we ask Claude about the stormy Boston morning from the previous step.

```python
response = client.messages.create(**briefing_request("44013", end, test_hours))
answer = read_answer(response)

print(f"Boston, {end:%Y-%m-%d %H:%M} UTC")
print("Highest hourly wind:", test_hours["avg_wind_kt"].max(), "kt | Strongest gust:",
      test_hours["max_gust_kt"].max(), "kt | Highest waves:", test_hours["max_wave_ft"].max(), "ft")
print("NWS limits:", "above" if above_limits("44013", test_hours) else "below")
print("Decision:", answer["decision"])
print("Briefing:", answer["briefing"])
```

**Output (partial screenshot):**

<img src="images\img3-test-briefing.png">

Claude chose "stay in port". The briefing names the hour when the wind passed the 25-knot limit, the gusts of up to `49` knots, the waves of almost 8 feet with their short period and the cold water, and it notes that the conditions are still getting worse.

### Sending Every Morning of 2025 as One Batch

A briefing for every morning of 2025 at three buoys means 1,095 requests. Sending them one after another would take more than an hour. The [Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing) accepts all of them in one call and works through them in the background at half the normal price. A batch can take up to 24 hours, although most finish much sooner.

The script below fetches the hourly values of the whole year with one `GROUP BY RANGE` query per buoy, cuts out the 12-hour window of each morning, and adds one request per morning to the batch. The `custom_id` of each request holds the buoy and the date, so we can match the answers to the mornings later. The `mornings` DataFrame keeps the highest wind, gust and wave of each window and the result of our rule.

```python
# One GridDB query per buoy returns the hourly values of the whole year
year_hours = {buoy_id: hourly_readings(buoy_id, pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))
              for buoy_id in BUOYS}

batch_requests = []
mornings = []
for buoy_id, hours in year_hours.items():
    for day in pd.date_range("2025-01-01", "2025-12-31"):
        start, end = morning_window(buoy_id, day)
        window = hours[(hours["obs_time"] >= start) & (hours["obs_time"] < end)]
        custom_id = f"{buoy_id}-{day:%Y-%m-%d}"
        batch_requests.append({"custom_id": custom_id, "params": briefing_request(buoy_id, end, window)})
        mornings.append({
            "custom_id": custom_id,
            "buoy_id": buoy_id,
            "briefing_time": end,
            "max_wind_kt": window["avg_wind_kt"].max(),
            "max_gust_kt": window["max_gust_kt"].max(),
            "max_wave_ft": window["max_wave_ft"].max(),
            "nws_limits": "above" if above_limits(buoy_id, window) else "below",
        })
mornings = pd.DataFrame(mornings)

batch = client.messages.batches.create(requests=batch_requests)
print("Requests:", len(batch_requests), "| Status:", batch.processing_status)
print(mornings.groupby("buoy_id")["nws_limits"].value_counts().unstack().to_string())
```

**Output:**

```
Requests: 1095 | Status: in_progress
nws_limits  above  below
buoy_id                 
42036          39    326
44013          80    285
46025          14    351
```

All `1,095` requests went into one batch. Before any answer comes back, our rule already puts `80` Boston mornings above the advisory limits, compared with `39` at Tampa and `14` at Santa Monica.

The next script asks the API for the state of the batch every 30 seconds until it ends.

```python
while True:
    batch = client.messages.batches.retrieve(batch.id)
    if batch.processing_status == "ended":
        break
    time.sleep(30)

print(f"The batch took {(batch.ended_at - batch.created_at).total_seconds() / 60:.1f} minutes")
print("Succeeded:", batch.request_counts.succeeded, "| Errored:", batch.request_counts.errored,
      "| Expired:", batch.request_counts.expired)
```

**Output:**

```
The batch took 2.0 minutes
Succeeded: 1095 | Errored: 0 | Expired: 0
```

The batch was done after `2.0` minutes, far below the 24-hour limit, and all `1,095` requests succeeded.

We then read the results. Each result carries the `custom_id` of its request, so we can join the answers to the `mornings` DataFrame. We also check the stop reason, because a reply that stopped with `refusal` has no answer to read.

```python
answers = []
for result in client.messages.batches.results(batch.id):
    if result.result.type != "succeeded":
        print(result.custom_id, result.result.type)
        continue
    message = result.result.message
    if message.stop_reason == "refusal":
        print(result.custom_id, "was refused")
        continue
    answer = read_answer(message)
    answers.append({
        "custom_id": result.custom_id,
        "decision": answer["decision"],
        "briefing": answer["briefing"],
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    })

briefings = mornings.merge(pd.DataFrame(answers), on="custom_id")

# A batch costs half the normal price: $1 per million input tokens and $5 per million output tokens
batch_cost = (briefings["input_tokens"].sum() * 1 + briefings["output_tokens"].sum() * 5) / 1e6
print(f"Briefings: {len(briefings)} | Tokens: {briefings['input_tokens'].sum()} in, "
      f"{briefings['output_tokens'].sum()} out | Cost: ${batch_cost:.2f}")
print(briefings["decision"].value_counts().to_string())
```

**Output:**

```
Briefings: 1095 | Tokens: 1181626 in, 216561 out | Cost: $2.26
decision
go              784
caution         214
stay in port     97
```

The year of briefings used `1,181,626` input tokens and `216,561` output tokens, about 1,080 and 200 per morning, and cost `$2.26`. Sending the same requests one at a time would have cost twice as much. Claude said "go" on `784` mornings, "caution" on `214` and "stay in port" on `97`.


## Storing the Briefings in GridDB

The following script writes the briefings to the `sea_briefings` container.

```python
columns = [c["name"] for c in containers["sea_briefings"][2]]
briefing_upload = briefings[columns].copy()
briefing_upload["briefing_time"] = to_griddb_time(briefing_upload["briefing_time"])
insert_rows("sea_briefings", briefing_upload)
```

**Output:**

```
sea_briefings: inserted 1095 / 1095 rows
```

GridDB now holds all `1,095` briefings beside the readings they are based on.


## Comparing Claude with the Small Craft Advisory Limits

Now we can compare Claude's decisions with the simple rule. The query below counts the mornings for each buoy, rule result and decision, and pandas turns the counts into a table.

```python
versus = sql_df("""
    SELECT buoy_id, nws_limits, decision, COUNT(*) AS mornings
    FROM sea_briefings
    GROUP BY buoy_id, nws_limits, decision
""")
comparison = (versus.pivot_table(index=["buoy_id", "nws_limits"], columns="decision",
                                 values="mornings", fill_value=0)
              .reindex(columns=["go", "caution", "stay in port"], fill_value=0)
              .astype(int))
print(comparison.to_string())
```

**Output:**

```
decision             go  caution  stay in port
buoy_id nws_limits                            
42036   above         3       11            25
        below       258       65             3
44013   above         6       20            54
        below       180       97             8
46025   above         2        5             7
        below       335       16             0
```

On the `133` mornings that reached the limits, Claude said "stay in port" `86` times and "caution" `36` times. On the `962` mornings below the limits, it said "go" `773` times, and most of the other `189` got a caution, mainly at Boston (`97`) and Tampa (`65`). The caution mornings at these two buoys had an average highest wind of about 17 knots with gusts of 23 to 24 knots, so Claude warns about gusty mornings before the average wind reaches the limit. At Santa Monica, Claude never kept the boats in port on a morning below the limits.

The most interesting mornings are the ones where Claude and the rule point in opposite directions: Claude says "go" although the limits were reached, or "stay in port" although they were not. The next query finds these mornings and prints the four with the strongest gusts.

```python
odd = sql_df("""
    SELECT buoy_id, STRFTIME('%Y-%m-%d', briefing_time) AS day, nws_limits, decision,
           max_wind_kt, max_gust_kt, max_wave_ft, briefing
    FROM sea_briefings
    WHERE (nws_limits = 'above' AND decision = 'go')
       OR (nws_limits = 'below' AND decision = 'stay in port')
    ORDER BY max_gust_kt DESC
""")
print(f"{len(odd)} mornings where Claude and the limits point opposite ways\n")
for _, row in odd.head(4).iterrows():
    print(f"{BUOYS[row['buoy_id']]['name']}, {row['day']}: limits {row['nws_limits']}, Claude says {row['decision'].upper()}")
    print(f"  wind {row['max_wind_kt']} kt, gusts {row['max_gust_kt']} kt, waves {row['max_wave_ft']} ft")
    print(f"  {row['briefing']}")
    print()
```

**Output (partial screenshot):**

<img src="images\img4-opposite-calls.png">

Only `22` of the `1,095` mornings point the opposite way. In the two "go" cases at the top, the limits were reached during the night but not at the time of the briefing. At Boston on December 5 the wind had dropped from 27 to about 9 knots by 11:00 UTC, and at Tampa on July 15 a squall with gusts of 38 knots had passed by 04:00 UTC. Our rule looks only at the highest value of the 12 hours, while Claude follows the trend. The two "stay in port" cases at Boston go the other way: the average wind stayed just under 25 knots, but the gusts reached `34.8` knots, the waves were short and steep, and the water was colder than 9 °C.


## Visualizing the Results

The three charts below show the decisions over the year, the wind and wave values behind them, and how the decisions change from month to month.

#### Chart 1: Claude's Decision for Every Morning of 2025

The first chart draws one colored bar per morning and buoy.

```python
DECISIONS = ["go", "caution", "stay in port"]
COLORS = {"go": "#2ca02c", "caution": "#ff9f1c", "stay in port": "#d62728"}

fig, ax = plt.subplots(figsize=(14, 3.8))
for row, buoy_id in enumerate(BUOYS):
    data = briefings[briefings["buoy_id"] == buoy_id]
    ax.bar(data["briefing_time"].dt.normalize(), 0.8, bottom=row - 0.4, width=1.0,
           color=data["decision"].map(COLORS))
ax.set_yticks(range(len(BUOYS)))
ax.set_yticklabels([f"{b['name']} ({buoy_id})" for buoy_id, b in BUOYS.items()])
ax.invert_yaxis()
ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.legend(handles=[Patch(color=COLORS[d], label=d) for d in DECISIONS], ncol=3,
          loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.set_title("Claude's morning decision at three NOAA buoys in 2025")
plt.tight_layout()
plt.savefig("images/img5-decisions-2025.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img5-decisions-2025.png">

Green covers the summer at all three buoys. Boston has the most red and orange, with long rough stretches from January to April and again from October to December. The rough mornings at Tampa fall in the same months but come in shorter spells, and Santa Monica stays green for most of the year, with single red mornings in January, March, April, October and December.

#### Chart 2: Wind, Waves and the Decision of Each Morning

The second chart places every morning by its highest hourly wind and its highest wave, with the advisory limits drawn as a dashed line for the wind and a dotted line for the waves.

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (buoy_id, buoy) in zip(axes, BUOYS.items()):
    data = briefings[briefings["buoy_id"] == buoy_id]
    for decision in DECISIONS:
        subset = data[data["decision"] == decision]
        ax.scatter(subset["max_wind_kt"], subset["max_wave_ft"], s=14, alpha=0.7,
                   color=COLORS[decision], label=f"{decision} ({len(subset)})")
    ax.axvline(buoy["wind_limit_kt"], color="black", linestyle="--", linewidth=1)
    ax.axhline(buoy["wave_limit_ft"], color="black", linestyle=":", linewidth=1)
    ax.set_title(f"{buoy['name']} ({buoy_id}): limits {buoy['wind_limit_kt']} kt / {buoy['wave_limit_ft']} ft")
    ax.set_xlabel("Highest hourly wind in the 12 hours (knots)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Highest waves in the 12 hours (feet)")
plt.tight_layout()
plt.savefig("images/img6-wind-waves-decisions.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img6-wind-waves-decisions.png">

Most red points lie to the right of the dashed wind line or above the dotted wave line, and the orange points gather just below these lines. At Boston, the "stay in port" mornings had an average highest wind of `23.7` knots, gusts of `32.6` knots and waves of `7.0` feet, while the "go" mornings had `11.1` knots, `15.3` knots and `2.5` feet. At Santa Monica, waves of 4 to 8 feet are common even when the wind is light, and Claude still says "go" on most of these mornings because the wave limit there is 10 feet.

#### Chart 3: Decisions by Month

The third chart counts the decisions of each month with an `EXTRACT(MONTH, ...)` query on the `sea_briefings` container.

```python
monthly = sql_df("""
    SELECT buoy_id, EXTRACT(MONTH, briefing_time) AS month, decision, COUNT(*) AS mornings
    FROM sea_briefings
    GROUP BY buoy_id, month, decision
""")
months = range(1, 13)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, (buoy_id, buoy) in zip(axes, BUOYS.items()):
    table = (monthly[monthly["buoy_id"] == buoy_id]
             .pivot_table(index="month", columns="decision", values="mornings", fill_value=0)
             .reindex(index=months, columns=DECISIONS, fill_value=0))
    bottom = np.zeros(12)
    for decision in DECISIONS:
        ax.bar(months, table[decision], bottom=bottom, color=COLORS[decision], label=decision)
        bottom += table[decision].values
    ax.set_xticks(list(months))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8)
    ax.set_title(f"{buoy['name']} ({buoy_id})")
axes[0].set_ylabel("Mornings")
fig.legend(handles=[Patch(color=COLORS[d], label=d) for d in DECISIONS], ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, -0.06))
plt.tight_layout()
plt.savefig("images/img7-decisions-by-month.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img7-decisions-by-month.png">

Boston shows the strongest change over the year. In January and February Claude said "go" on only `4` mornings each, while in July it said "go" on `29` of the `31` mornings. At Tampa the roughest months were January and October. Santa Monica had at least `20` "go" mornings in every month, and March was its least calm month, with `9` cautions and `2` stays in port.


## Conclusion

This tutorial put a full year of readings from three NOAA buoys, `157,556` rows in total, into GridDB time series containers and averaged them by the hour with `GROUP BY RANGE`. Claude turned the 12 hours before each morning into a short briefing with a decision. With the Message Batches API, all 1,095 briefings of 2025 took `2.0` minutes and cost `$2.26`. Claude said "stay in port" on `86` of the `133` mornings that reached the small craft advisory limits and "go" on `773` of the `962` that did not. Where it went against the limits, the briefings we printed explain why, for example a squall that had already passed or strong gusts just under the limit.

You can run the same steps every morning, because NDBC also publishes the latest readings of each buoy. You can also add more buoys, put the official marine forecast into the request, or write separate briefings for different boat sizes. Keep in mind that a briefing built only from past buoy readings is not a forecast, so it does not replace the official marine forecast before you leave the harbor.

All the code of this tutorial is in the notebook in my [GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Checking%20Sea%20Conditions%20for%20Sailors%20with%20Claude%20and%20GridDB). Questions about GridDB itself are welcome on Stack Overflow, where the GridDB team watches the `griddb` tag.
