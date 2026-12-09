Every time a tornado touches down in the United States, the [National Weather Service](https://www.weather.gov/about/) (NWS) records it in the Storm Events Database. The NWS is the US government agency that issues weather forecasts and warnings, and it is part of the National Oceanic and Atmospheric Administration ([NOAA](https://www.noaa.gov/)). Each record has a few numbers, such as the EF rating (the strength of the tornado), the path length and the number of injuries. It also has a short text written by the forecasters who surveyed the damage. The text often holds the most useful facts: how many homes were damaged or destroyed, how fast the winds were, and whether trees and power lines came down. These facts are not in the numeric columns, so you cannot count or compare them without reading every report. You can use [Claude](https://platform.claude.com/docs/en/models/overview) to read the reports for you and turn the text into structured data, and a database like [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) to store and query the results.

In this article, we will extract facts from 1,644 tornado reports of 2025 with the Claude [Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing) from [Anthropic](https://www.anthropic.com/) and GridDB Cloud. You will download the reports from NOAA, store them in GridDB and read them back with SQL. We will send all reports to Claude in one batch, which costs half the price of normal API calls, and use structured outputs so that every answer comes back as JSON with the same fields. We then store the extracted facts in GridDB and use SQL to check them against the official columns and to answer questions that the official columns cannot answer, such as how many homes tornadoes destroyed in each month. At the end, Claude also writes the plotting code for three charts.


**Prerequisites**:
For this article, you need:

* Access to a GridDB Cloud database. You can get GridDB Cloud through the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo) and start on its free plan. The [Azure Marketplace sign-up post](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) walks you through the purchase, and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) covers the database user and the IP allowlist.
* An Anthropic API key. You can generate one in the [Anthropic console](https://platform.claude.com/). Batch requests use the same key as normal requests.
* Java, along with the GridDB JDBC jar files from your GridDB Cloud dashboard. We use the JDBC driver for all SQL queries in this article.

The reports go into GridDB through the Web API, and every query after that runs over JDBC.

Note: You can download the notebook of this tutorial from my [GitHub repository of GridDB blogs](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Extracting%20Tornado%20Damage%20Facts%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

The script below installs four libraries. We use `anthropic` for the single test request and for the batch, `python-dotenv` to read the `.env` file, and `JPype1` with `jaydebeapi` to talk to GridDB over JDBC.

```
!pip install python-dotenv
!pip install anthropic
!pip install JPype1
!pip install jaydebeapi
```

Next, we import the libraries. The `Request` and `MessageCreateParamsNonStreaming` types from the `anthropic` package describe one request inside a batch.

```python
import os
import re
import glob
import json
import time
import base64
import urllib.parse

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jpype
import jaydebeapi
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Downloading the 2025 Tornado Reports

The [NOAA Storm Events Database](https://www.ncei.noaa.gov/stormevents/) publishes one CSV file per year with every storm event recorded in the United States. NOAA updates these files from time to time and puts the update date into the file name, for example `c20261119`. The script below reads the folder listing, picks the newest file for 2025 and keeps only the tornado reports.

```python
NOAA_DIR = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"

# NOAA republishes each yearly file with a new date in its name, so we look up the newest one.
listing = requests.get(NOAA_DIR).text
latest = sorted(set(re.findall(r"StormEvents_details-ftp_v1\.0_d2025_c\d+\.csv\.gz", listing)))[-1]

events = pd.read_csv(NOAA_DIR + latest, low_memory=False)
tornadoes = events[events["EVENT_TYPE"] == "Tornado"].copy()

print("File:", latest)
print("All storm events in 2025:", len(events))
print("Tornado reports:", len(tornadoes))
```

**Output:**

```
File: StormEvents_details-ftp_v1.0_d2025_c20261119.csv.gz
All storm events in 2025: 73505
Tornado reports: 1644
```

The 2025 file holds `73,505` storm events of all kinds, such as hail, floods and heat waves. `1,644` of them are tornadoes.

The original file has 51 columns. The following script keeps the ones we need and gives them shorter names. The `BEGIN_DATE_TIME` column becomes a real timestamp, and the `damage_to_usd` function turns damage strings such as `2.50K` into dollars. The script saves the result as `tornado_reports_2025.csv`.

```python
def damage_to_usd(value):
    # NOAA writes damage as text, for example 2.50K or 1.20M.
    if pd.isna(value):
        return np.nan
    value = str(value).strip().upper()
    scale = {"K": 1e3, "M": 1e6, "B": 1e9}.get(value[-1:], 1)
    number = value[:-1] if value[-1:] in ("K", "M", "B") else value
    return float(number or 0) * scale

reports = pd.DataFrame({
    "event_id": tornadoes["EVENT_ID"].astype("int64"),
    "begin_ts": pd.to_datetime(tornadoes["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S"),
    "state": tornadoes["STATE"].str.title(),
    "county": tornadoes["CZ_NAME"].str.title(),
    "ef_scale": tornadoes["TOR_F_SCALE"],
    "length_miles": tornadoes["TOR_LENGTH"].astype("float64"),
    "width_yards": tornadoes["TOR_WIDTH"].astype("float64"),
    "injuries": tornadoes["INJURIES_DIRECT"].astype("int64"),
    "deaths": tornadoes["DEATHS_DIRECT"].astype("int64"),
    "damage_usd": tornadoes["DAMAGE_PROPERTY"].map(damage_to_usd),
    "narrative": tornadoes["EVENT_NARRATIVE"].fillna(""),
}).sort_values("begin_ts").reset_index(drop=True)

reports.to_csv("tornado_reports_2025.csv", index=False)
print(reports.shape)
reports.head()
```

**Output:**

<img src="images\img1-tornado-reports.png">

We now have `1,644` reports in `11` columns, from January 3 to December 28, 2025. The times are local times of the area where the tornado happened. The `narrative` column holds the text we will send to Claude. Half of the narratives are longer than `433` characters.

Here is what the official values in the table mean:

* `ef_scale`: the rating on the [Enhanced Fujita (EF) scale](https://www.spc.noaa.gov/efscale/), from `EF0` for the weakest tornadoes to `EF5` for the strongest. The forecasters choose the rating from the damage they find, because the damage shows how fast the winds were. `EFU` means the rating is unknown.
* `length_miles`: the path length, which is the distance in miles that the tornado traveled on the ground.
* `width_yards`: the width of the damage path at its widest point, in yards.
* `injuries` and `deaths`: the direct counts, which include only the people hurt or killed by the tornado itself.
* `damage_usd`: the estimated damage to property in US dollars. `298` reports leave it empty and `630` give `0`, so only `716` reports have a damage amount.

The following script prints one report to show what the text looks like.

```python
example = reports.loc[reports["event_id"] == 1259920].iloc[0]
print(example[["event_id", "state", "county", "ef_scale", "length_miles", "width_yards", "injuries", "deaths", "damage_usd"]].to_string())
print()
print(example["narrative"])
```

**Output:**

```
event_id            1259920
state           Mississippi
county            Issaquena
ef_scale                EF2
length_miles           8.86
width_yards          1600.0
injuries                  0
deaths                    0
damage_usd              0.0

An EF-2 tornado began near the bank of the Mississippi River in Issaquena County on the north side of Mayersville. It snapped some hardwood trees and power poles and damaged the roof of a home. As it continued along its path to the northeast, it completely destroyed a mobile home and leveled a barn. Pivots in a farmfield were overturned, and the roof of a home was damaged. The tornado tracked northeastward into Grace community where the most intense damage occurred. Several roofs were removed from homes, and dozens of power poles were snapped. The second story of a two-story home was collapsed and the roof of an older home was collapsed with debris strewn across the field. Hardwood trees were also snapped. The tornado crossed into Sharkey County near MS Highway 16 then continued northeast towards Nitta Yuma and US Highway 61. Numerous power poles were snapped along with softwood trees. The tornado continued towards Delta City. Damage became more sporadic with minor roof damage to an outbuilding and damage to a carport. The tornado dissipated just east of Delta City. The maximum estimated wind speeds in Issaquena County were 130 mph. The total path length was about 19.7 miles across the two counties.
```

The numeric columns say that this EF2 tornado was `8.86` miles long and caused no injuries. The text adds much more: a destroyed mobile home, a leveled barn, several damaged homes, dozens of snapped power poles and peak winds of `130` mph. It also explains why the length looks short. NOAA splits a tornado that crosses a county line into one record per county, and the full path was `19.7` miles.


## Storing the Reports in GridDB

In this section, we store the reports in GridDB Cloud with the Web API.

### Creating a GridDB Connection

Run the following script to check that GridDB Cloud accepts your credentials. The URL, username and password come from the `.env` file. The script also builds the `headers` that we send with every Web API request.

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

The `200` code means the connection works. A `403` usually means that your IP address is missing from the Web API allowlist, which you can fix by following the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/).

### Creating the Containers

We create two collection containers. `tornado_reports` holds the reports, with `event_id` as the row key. `tornado_facts` will hold the facts that Claude extracts, one row per report with the same `event_id`, so we can join the two containers with SQL later. The columns of `tornado_reports` come from the pandas data types, while we write the columns of `tornado_facts` by hand because the facts do not exist yet.

```python
# Mapping pandas dtypes to GridDB types
type_mapping = {
    "int64":      "LONG",
    "float64":    "DOUBLE",
    "bool":       "BOOL",
    "datetime64[ns]": "TIMESTAMP",
    "object":     "STRING",
}

report_columns = [{"name": col, "type": type_mapping.get(str(dtype), "STRING")}
                  for col, dtype in reports.dtypes.items()]

# Claude fills this second container later, one row per report.
fact_columns = [
    {"name": "event_id", "type": "LONG"},
    {"name": "homes_damaged", "type": "LONG"},
    {"name": "homes_destroyed", "type": "LONG"},
    {"name": "other_buildings_damaged", "type": "LONG"},
    {"name": "vehicles_damaged", "type": "LONG"},
    {"name": "injuries", "type": "LONG"},
    {"name": "deaths", "type": "LONG"},
    {"name": "peak_wind_mph", "type": "LONG"},
    {"name": "ef_rating", "type": "STRING"},
    {"name": "path_length_miles", "type": "DOUBLE"},
    {"name": "max_width_yards", "type": "LONG"},
    {"name": "trees_down", "type": "BOOL"},
    {"name": "power_lines_down", "type": "BOOL"},
    {"name": "main_damage", "type": "STRING"},
]

url = f"{base_url}/containers"
for name, columns in [("tornado_reports", report_columns), ("tornado_facts", fact_columns)]:
    payload = json.dumps({
        "container_name": name,
        "container_type": "COLLECTION",
        "rowkey": True,
        "columns": columns
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{name} - Status Code: {response.status_code}")
    print("   ", [f"{c['name']}:{c['type']}" for c in columns])
```

**Output:**

```
tornado_reports - Status Code: 201
    ['event_id:LONG', 'begin_ts:TIMESTAMP', 'state:STRING', 'county:STRING', 'ef_scale:STRING', 'length_miles:DOUBLE', 'width_yards:DOUBLE', 'injuries:LONG', 'deaths:LONG', 'damage_usd:DOUBLE', 'narrative:STRING']
tornado_facts - Status Code: 201
    ['event_id:LONG', 'homes_damaged:LONG', 'homes_destroyed:LONG', 'other_buildings_damaged:LONG', 'vehicles_damaged:LONG', 'injuries:LONG', 'deaths:LONG', 'peak_wind_mph:LONG', 'ef_rating:STRING', 'path_length_miles:DOUBLE', 'max_width_yards:LONG', 'trees_down:BOOL', 'power_lines_down:BOOL', 'main_damage:STRING']
```

Both containers return `201`, so GridDB created them. Note that `begin_ts` became a `TIMESTAMP` column, which lets us use time functions such as `EXTRACT` on it later.

### Inserting the Reports

The next script uploads the reports. The `to_griddb_time` function writes each timestamp in the ISO 8601 form that GridDB reads, `format_row` replaces missing values with `None` and writes `True` and `False` as text, and `insert_rows` sends 1,000 rows per request. We use smaller requests than usual here because each row carries a long narrative.

```python
def to_griddb_time(series):
    # GridDB reads a TIMESTAMP from an ISO 8601 string that ends in Z.
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

def format_row(row):
    formatted = []
    for item in row:
        if isinstance(item, np.generic):
            item = item.item()
        if item is None or (isinstance(item, float) and np.isnan(item)):
            formatted.append(None)
        elif isinstance(item, bool):
            formatted.append(str(item).lower())
        elif isinstance(item, (int, float)):
            formatted.append(item)
        else:
            formatted.append(str(item))
    return formatted

def insert_rows(container_name, df, batch_size=1000):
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

upload = reports.copy()
upload["begin_ts"] = to_griddb_time(upload["begin_ts"])
insert_rows("tornado_reports", upload)
```

**Output:**

```
tornado_reports: inserted 1644 / 1644 rows
```

All `1,644` reports are now in the `tornado_reports` container, the same number as the rows in our DataFrame.


## Reading the Reports with SQL over JDBC

We use the GridDB JDBC driver for every query from here on. The driver needs three things from the GridDB Cloud dashboard. First, download the library bundle from the Support page and copy the jar files from its `JDBC` folder into a `jars` folder beside the notebook. Second, open your cluster's Overview page and copy its notification provider URL into `.env` as `azure_provider_url`. Third, allow your IP address for JDBC connections, which is a separate list from the Web API list, on the GRIDDB ACCESS tab. In the code, `connectionRoute=PUBLIC` makes the driver use the public address of the cluster. This [GridDB blog post](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) describes the same setup with screenshots.

### Opening the JDBC Connection

The script below starts Java with the jar files, connects to GridDB and defines `sql_df`, which returns the result of a query as a pandas DataFrame. As a first query, we count the tornadoes, injuries and deaths for each EF rating.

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

by_rating = sql_df("""
    SELECT ef_scale, COUNT(*) AS tornadoes, SUM(injuries) AS injuries, SUM(deaths) AS deaths,
           ROUND(AVG(length_miles), 2) AS avg_length_miles
    FROM tornado_reports
    GROUP BY ef_scale
    ORDER BY ef_scale
""")
print(by_rating.to_string(index=False))
```

**Output:**

```
ef_scale  tornadoes  injuries  deaths  avg_length_miles
     EF0        500         7       0              2.24
     EF1        655        67       4              4.74
     EF2        184        76      10              7.95
     EF3         43        91      25             12.70
     EF4          6        11      25             16.27
     EF5          1         0       0              5.40
     EFU        255         0       0              1.05
```

EF1 is the most common rating with `655` tornadoes, followed by EF0 with `500`. The `6` EF4 tornadoes killed as many people as the `43` EF3 tornadoes, `25` each. `255` tornadoes are rated EFU, which means the forecasters could not find damage to rate, usually because the tornado stayed over open land.


## Extracting Facts with the Claude Batch API

Now comes the extraction. We want the same set of facts from every report, so we first test the instructions on one report and then send all reports in one batch.

### Writing the Extraction Instructions

The system prompt explains each field we want and tells Claude to return `null` when the report does not give a number. This rule matters, because a guess would look like a real number later in our SQL results.

`FACT_SCHEMA` describes the answer we expect. We pass it in `output_config`, which turns on structured outputs: Claude's reply is always valid JSON that follows the schema. The `nullable` helper allows `null` for every count, and the `enum` list limits `ef_rating` to `EF0` to `EF5` and `EFU`, so we never get a mix of forms such as `EF-2` and `EF2`. The `request_params` function builds one request, and we use it for both the test and the batch.

```python
SYSTEM_PROMPT = """You read tornado reports written by the US National Weather Service and turn them into structured data.
Use only what the report says. If the report does not give a number, return null for it. Do not guess.
- homes_damaged: homes, houses, residences, mobile homes or apartments that were damaged but not destroyed.
- homes_destroyed: homes that were destroyed, flattened, swept away or left with only the floor or foundation.
- other_buildings_damaged: barns, sheds, garages, outbuildings, businesses, churches, schools and other
  buildings that are not homes, damaged or destroyed.
- vehicles_damaged: cars, trucks, RVs, trailers or other vehicles that were damaged or overturned (not mobile homes).
- injuries and deaths: people injured or killed by this tornado.
- peak_wind_mph: the estimated peak wind speed. If the report gives a range, use the top of the range.
- ef_rating: the rating written in the report.
- path_length_miles and max_width_yards: the values written in the report.
- trees_down and power_lines_down: true if the report says trees or power lines/poles were snapped, uprooted or knocked down.
- main_damage: what the tornado mainly damaged, in 10 words or fewer, or "no damage reported"."""

def nullable(json_type, **extra):
    return {"anyOf": [{"type": json_type, **extra}, {"type": "null"}]}

FACT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["homes_damaged", "homes_destroyed", "other_buildings_damaged", "vehicles_damaged",
                 "injuries", "deaths", "peak_wind_mph", "ef_rating", "path_length_miles",
                 "max_width_yards", "trees_down", "power_lines_down", "main_damage"],
    "properties": {
        "homes_damaged": nullable("integer"),
        "homes_destroyed": nullable("integer"),
        "other_buildings_damaged": nullable("integer"),
        "vehicles_damaged": nullable("integer"),
        "injuries": nullable("integer"),
        "deaths": nullable("integer"),
        "peak_wind_mph": nullable("integer"),
        "ef_rating": nullable("string", enum=["EF0", "EF1", "EF2", "EF3", "EF4", "EF5", "EFU"]),
        "path_length_miles": nullable("number"),
        "max_width_yards": nullable("integer"),
        "trees_down": {"type": "boolean"},
        "power_lines_down": {"type": "boolean"},
        "main_damage": {"type": "string"},
    },
}

def request_params(narrative):
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 1000,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": narrative}],
        "output_config": {"format": {"type": "json_schema", "schema": FACT_SCHEMA}},
    }
```

### Testing One Report

Before we send 1,644 requests, the following script sends the Mississippi report from above as a single request. All requests in this article go to Claude Sonnet 4.6. If you prefer another model, change `model` in `request_params`.

```python
client = anthropic.Anthropic()

response = client.messages.create(**request_params(example["narrative"]))
print(json.dumps(json.loads(response.content[0].text), indent=2))
print("Input tokens:", response.usage.input_tokens, "| Output tokens:", response.usage.output_tokens)
```

**Output:**

```
{
  "homes_damaged": 4,
  "homes_destroyed": 1,
  "other_buildings_damaged": 2,
  "vehicles_damaged": null,
  "injuries": null,
  "deaths": null,
  "peak_wind_mph": 130,
  "ef_rating": "EF2",
  "path_length_miles": 19.7,
  "max_width_yards": null,
  "trees_down": true,
  "power_lines_down": true,
  "main_damage": "roofs damaged, mobile home destroyed, barn leveled"
}
Input tokens: 1417 | Output tokens: 102
```

Claude found the destroyed mobile home, the 4 damaged homes that the text mentions one by one, the leveled barn and the damaged outbuilding. It also picked up the `130` mph peak wind and the full path of `19.7` miles, and returned `null` for injuries, deaths, vehicles and the width, because the text gives no numbers for them. The request used `1,417` input tokens and `102` output tokens.

### Sending All Reports as One Batch

The Message Batches API takes a list of requests and processes them in the background. Each request has a `custom_id`, and we use the `event_id` so we can match every answer to its report. The script below reads the narratives from GridDB with SQL, builds one request per report and creates the batch.

```python
# We read the narratives back from GridDB, so the batch works on exactly what we stored.
narratives = sql_df("SELECT event_id, narrative FROM tornado_reports ORDER BY event_id")

batch = client.messages.batches.create(requests=[
    Request(custom_id=str(row.event_id),
            params=MessageCreateParamsNonStreaming(**request_params(row.narrative)))
    for row in narratives.itertuples()
])

print("Batch ID:", batch.id)
print("Requests:", len(narratives))
print("Status:", batch.processing_status)
```

**Output:**

```
Batch ID: msgbatch_01XeBiWAroLcvgNQbb2Cq5c5
Requests: 1644
Status: in_progress
```

A batch usually finishes within an hour. The next script checks its status every minute and stops when the status is `ended`.

```python
started = time.time()
while True:
    batch = client.messages.batches.retrieve(batch.id)
    counts = batch.request_counts
    print(f"{time.time() - started:5.0f}s  {batch.processing_status}  processing: {counts.processing}  "
          f"succeeded: {counts.succeeded}  errored: {counts.errored}")
    if batch.processing_status == "ended":
        break
    time.sleep(60)
```

**Output:**

```
    0s  in_progress  processing: 1644  succeeded: 0  errored: 0
   61s  in_progress  processing: 1644  succeeded: 0  errored: 0
  121s  in_progress  processing: 1644  succeeded: 0  errored: 0
  182s  in_progress  processing: 1644  succeeded: 0  errored: 0
  242s  ended  processing: 0  succeeded: 1644  errored: 0
```

The batch finished after about 4 minutes, and all `1,644` requests succeeded. The API allows up to 24 hours for a batch, so a short wait like this is not guaranteed.

### Collecting the Results

The results come back as a stream, and their order can differ from the order of the requests, which is why we use `custom_id` to tell them apart. The script below reads every result, parses the JSON answer, and adds up the tokens to estimate the cost at the batch price.

```python
facts, failed = [], []
input_tokens = output_tokens = 0
for result in client.messages.batches.results(batch.id):
    if result.result.type != "succeeded":
        failed.append((result.custom_id, result.result.type))
        continue
    message = result.result.message
    input_tokens += message.usage.input_tokens
    output_tokens += message.usage.output_tokens
    facts.append({"event_id": int(result.custom_id), **json.loads(message.content[0].text)})

facts = pd.DataFrame(facts).sort_values("event_id").reset_index(drop=True)

# Batch requests cost half the normal price: $1.50 per million input tokens and $7.50 per million output tokens for Sonnet 4.6.
cost = input_tokens / 1e6 * 1.50 + output_tokens / 1e6 * 7.50
print(f"Reports extracted: {len(facts)}, failed: {len(failed)}")
print(f"Tokens: {input_tokens:,} in, {output_tokens:,} out, about ${cost:.2f}")
facts.head()
```

**Output:**

<img src="images\img2-extracted-facts.png">

Claude extracted facts from all `1,644` reports, and no request failed. The batch used `2,089,928` input tokens and `168,173` output tokens, which comes to about `$4.40` at the batch price, half of what the same requests cost one at a time.


## Storing the Extracted Facts in GridDB

The script below inserts the facts into `tornado_facts`. Counts that are missing in some reports arrive in pandas as decimal numbers, so we turn them back into whole numbers or `None` first. Then we count with SQL how often each fact was found.

```python
fact_upload = facts[[c["name"] for c in fact_columns]].copy()
# Count columns with gaps arrive as floats, so we turn them back into whole numbers or None.
for col in [c["name"] for c in fact_columns if c["type"] == "LONG"]:
    fact_upload[col] = fact_upload[col].astype("Int64").astype(object).where(fact_upload[col].notna(), None)
insert_rows("tornado_facts", fact_upload)

print(sql_df("""
    SELECT COUNT(*) AS reports,
           COUNT(peak_wind_mph) AS with_peak_wind,
           COUNT(homes_damaged) AS with_homes_damaged,
           COUNT(homes_destroyed) AS with_homes_destroyed,
           SUM(CASE WHEN trees_down = TRUE THEN 1 ELSE 0 END) AS trees_down,
           SUM(CASE WHEN power_lines_down = TRUE THEN 1 ELSE 0 END) AS power_lines_down
    FROM tornado_facts
""").to_string(index=False))
```

**Output:**

```
tornado_facts: inserted 1644 / 1644 rows
 reports  with_peak_wind  with_homes_damaged  with_homes_destroyed  trees_down  power_lines_down
    1644             794                 399                   122        1180               247
```

`794` reports give a peak wind speed, `399` give the count of damaged homes and `122` the count of destroyed homes. `COUNT(column)` skips `null` values, so these counts tell us how often the text gives a fact as a number. Trees came down in `1,180` of the tornadoes, and power lines or poles in `247`.


## Checking the Facts Against the Official Data

Some facts in the text also exist as official columns, such as the EF rating, injuries and deaths. If Claude reads the text correctly, the two should agree in most reports.

### Ratings, Injuries and Deaths

The query below joins the two containers on `event_id`. For each fact, it counts the reports where the text gives a value, and how many of those values match the official column.

```python
agreement = sql_df("""
    SELECT COUNT(f.ef_rating) AS reports_with_rating,
           SUM(CASE WHEN f.ef_rating = r.ef_scale THEN 1 ELSE 0 END) AS rating_matches,
           COUNT(f.injuries) AS reports_with_injuries,
           SUM(CASE WHEN f.injuries = r.injuries THEN 1 ELSE 0 END) AS injuries_match,
           COUNT(f.deaths) AS reports_with_deaths,
           SUM(CASE WHEN f.deaths = r.deaths THEN 1 ELSE 0 END) AS deaths_match
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
""")
print(agreement.T.to_string(header=False))
```

**Output:**

```
reports_with_rating    886
rating_matches         809
reports_with_injuries  103
injuries_match          88
reports_with_deaths    106
deaths_match            94
```

When the text gives a rating, it matches the official rating in `809` of `886` reports, which is `91%`. Injuries match in `88` of `103` reports (`85%`), and deaths match in `94` of `106` (`89%`).

The next query lists the reports where the text and the official columns disagree.

```python
mismatches = sql_df("""
    SELECT r.event_id, r.state, r.ef_scale, f.ef_rating, r.injuries, f.injuries AS text_injuries,
           r.deaths, f.deaths AS text_deaths, r.length_miles, f.path_length_miles
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
    WHERE (f.ef_rating IS NOT NULL AND f.ef_rating <> r.ef_scale)
       OR (f.injuries IS NOT NULL AND f.injuries <> r.injuries)
       OR (f.deaths IS NOT NULL AND f.deaths <> r.deaths)
    ORDER BY r.event_id
""")
print(len(mismatches), "reports where the text and the official columns disagree")
mismatches.head(10)
```

**Output:**

<img src="images\img3-text-vs-official.png">

Most of the disagreements come from the way NOAA stores a tornado that crosses a county line. Each county gets its own record, with the length, rating and casualties of that county only, but every record of the tornado carries the same text, which describes the whole tornado. Report `1241245` shows this. Its record covers Ripley County in Missouri, where the tornado was rated EF2 over `19.63` miles, while the text starts with "A long track EF-4 tornado in Arkansas" and ends with a total path of `118` miles. Claude took the EF4 rating and the full length from the text, although the text also says that the tornado did EF2 damage in this county. Of the `77` reports with a different rating, the text gives the higher rating in `58`. The text also has more injuries than the record in `13` of the `15` injury mismatches, and more deaths in all `12` death mismatches.

### Peak Winds and EF Ratings

The EF scale rates a tornado by its estimated wind speed: 65 to 85 mph is EF0, 86 to 110 is EF1, 111 to 135 is EF2, 136 to 165 is EF3, 166 to 200 is EF4 and over 200 is EF5. The query below compares the peak wind that Claude found in the text with the official rating of each report. The `CASE` expression checks whether the wind falls inside the range of the rating.

```python
# Wind ranges of the Enhanced Fujita scale, in mph
wind_check = sql_df("""
    SELECT r.ef_scale, COUNT(*) AS reports_with_wind,
           MIN(f.peak_wind_mph) AS min_mph, ROUND(AVG(f.peak_wind_mph), 0) AS avg_mph, MAX(f.peak_wind_mph) AS max_mph,
           SUM(CASE WHEN (r.ef_scale = 'EF0' AND f.peak_wind_mph BETWEEN 65 AND 85)
                      OR (r.ef_scale = 'EF1' AND f.peak_wind_mph BETWEEN 86 AND 110)
                      OR (r.ef_scale = 'EF2' AND f.peak_wind_mph BETWEEN 111 AND 135)
                      OR (r.ef_scale = 'EF3' AND f.peak_wind_mph BETWEEN 136 AND 165)
                      OR (r.ef_scale = 'EF4' AND f.peak_wind_mph BETWEEN 166 AND 200)
                      OR (r.ef_scale = 'EF5' AND f.peak_wind_mph > 200) THEN 1 ELSE 0 END) AS inside_ef_range
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
    WHERE f.peak_wind_mph IS NOT NULL
    GROUP BY r.ef_scale
    ORDER BY r.ef_scale
""")
print(wind_check.to_string(index=False))
```

**Output:**

```
ef_scale  reports_with_wind  min_mph  avg_mph  max_mph  inside_ef_range
     EF0                224       50     80.0      127              207
     EF1                419       84    100.0      135              411
     EF2                116       95    122.0      165              113
     EF3                 27      140    154.0      170               25
     EF4                  6      170    180.0      210                5
     EF5                  1      266    266.0      266                1
     EFU                  1       47     47.0       47                0
```

Leaving out the single EFU report, `762` of the `793` winds (`96%`) fall inside the range of the official rating. `25` of the other `31` winds are above the range, `14` of them in EF0 records. These are mostly county records of longer tornadoes again. Report `1242512`, for example, is rated EF0 for Newton County in Georgia, but its text describes an EF1 tornado with winds of 100 to 105 mph that touched down in Butts County.


## Finding What the Official Columns Miss

The homes, buildings and vehicles in the text do not exist anywhere in the official data. With the facts stored in GridDB, we can now count them with SQL. The query below adds them up for each month. `EXTRACT(MONTH, r.begin_ts)` takes the month out of the timestamp. Note that GridDB writes `EXTRACT` with a comma, not with `FROM`.

```python
# COALESCE turns a missing count into 0, so a month or state without any number still adds up.
monthly = sql_df("""
    SELECT EXTRACT(MONTH, r.begin_ts) AS month, COUNT(*) AS tornadoes,
           SUM(COALESCE(f.homes_damaged, 0)) AS homes_damaged, SUM(COALESCE(f.homes_destroyed, 0)) AS homes_destroyed,
           SUM(COALESCE(f.other_buildings_damaged, 0)) AS other_buildings, SUM(COALESCE(f.vehicles_damaged, 0)) AS vehicles
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
    GROUP BY month
    ORDER BY month
""")
print(monthly.to_string(index=False))
```

**Output:**

```
 month  tornadoes  homes_damaged  homes_destroyed  other_buildings  vehicles
     1         19             18                0               17         0
     2         46             87                8               53         8
     3        318            285               41              231        45
     4        408            189               29              246        37
     5        330             88                7              208        21
     6        265             80               11              133        24
     7         94             13                4               26         3
     8         50              0                0                7         0
     9         59              8                4               24         7
    10         27             17                0               15         2
    11         12              4                0                7         2
    12         16              4                0               14         0
```

April had the most tornadoes with `408`, but March had the most damaged and destroyed homes, `285` and `41`. From July on, tornadoes became rare, and the texts mention very few damaged homes. Keep in mind that these totals only count reports that give a number. A report that says "several homes" or "dozens of homes" has `null` in this field, so the real totals are higher.

The next query ranks the states by the number of homes destroyed.

```python
# COALESCE also keeps states without numbers from being sorted to the top.
by_state = sql_df("""
    SELECT r.state, COUNT(*) AS tornadoes,
           SUM(COALESCE(f.homes_damaged, 0)) AS homes_damaged, SUM(COALESCE(f.homes_destroyed, 0)) AS homes_destroyed,
           SUM(r.deaths) AS deaths
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
    GROUP BY r.state
    ORDER BY homes_destroyed DESC, homes_damaged DESC
    LIMIT 10
""")
print(by_state.to_string(index=False))
```

**Output:**

```
       state  tornadoes  homes_damaged  homes_destroyed  deaths
 Mississippi        115            116               31       9
     Alabama         99             52               13       3
    Missouri        125             63               11      16
       Texas        143             61                7       0
North Dakota         91             12                6       3
South Dakota         20              4                5       0
     Indiana         70             38                4       1
    Kentucky         50             26                4      19
    Arkansas         67             16                4       0
     Georgia         54            175                3       0
```

Mississippi comes first with `31` destroyed and `116` damaged homes. Georgia has the most damaged homes in the list, `175`, but only `3` destroyed. Kentucky had the most deaths of these states, `19`, while the texts mention only `4` destroyed homes there.


## Visualizing the Results

To draw the charts, we ask Claude to write the plotting code. We pass `generate_and_run_chart` a DataFrame from GridDB and say in one sentence what the chart should show. Claude writes matplotlib code in reply. The function deletes any markdown fences, executes what is left and stores the figure in the `images` folder. The conversation is kept in `chart_history`, so Claude knows the earlier charts and keeps the same look.

```python
chart_history = []

def generate_and_run_chart(df, request, save_path=None):
    data = f"""Columns and dtypes:
{df.dtypes.to_string()}

The complete data:
{df.to_csv(index=False)}"""

    if not chart_history:
        content = f"""I have a small pandas DataFrame named `chart_df` that I already queried from GridDB.

{data}

Write Python code using pandas and matplotlib to draw: {request}

RULES:
- Return ONLY Python code, no markdown fences, no explanation
- The DataFrame is available as `chart_df`; matplotlib.pyplot is imported as plt and numpy as np
- Use a figure size around (11, 6) unless the request asks for another size
- Always include plt.tight_layout() and plt.show()
- Add a clear title and axis labels
- Use plain text in titles, labels and annotations: no em dashes, no emoji or symbols
- Make sure labels, annotations and the legend do not overlap the data or each other
- I will send a new `chart_df` with each later request; keep the same rules"""
    else:
        content = f"""New `chart_df`:

{data}

Draw: {request}"""

    chart_history.append({"role": "user", "content": content})
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4000,
        messages=chart_history
    )
    raw = response.content[0].text
    chart_history.append({"role": "assistant", "content": raw})

    code = re.sub(r'^```python\s*', '', raw, flags=re.MULTILINE)
    code = re.sub(r'^```\s*$', '', code, flags=re.MULTILINE).strip()
    code = re.sub(r'^\s*plt\.show\(\)\s*$', '', code, flags=re.MULTILINE)

    globals()["chart_df"] = df
    exec(code, globals())
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.show()
```

#### Chart 1: Homes Damaged and Destroyed per Month

```python
# Chart 1: homes damaged and destroyed in each month of 2025
os.makedirs("images", exist_ok=True)
generate_and_run_chart(monthly,
    "a grouped bar chart of homes_damaged and homes_destroyed for each month (use month names on the x-axis), "
    "with the number of tornadoes as a line on a second y-axis.",
    save_path="images/img4-homes-per-month.png")
```

**Output:**

<img src="images\img4-homes-per-month.png">

The bars show the same peak in March and April as the table. The line shows that the number of tornadoes stayed high until June, while the number of damaged homes dropped after March.

#### Chart 2: Peak Wind Speed by EF Rating

This chart puts every peak wind from the text next to the official wind range of its rating.

```python
# Chart 2: every extracted peak wind next to the official EF range
winds = sql_df("""
    SELECT r.ef_scale, f.peak_wind_mph
    FROM tornado_facts f JOIN tornado_reports r ON f.event_id = r.event_id
    WHERE f.peak_wind_mph IS NOT NULL AND r.ef_scale <> 'EFU'
""")
generate_and_run_chart(winds,
    "a strip plot of peak_wind_mph for each ef_scale from EF0 to EF5, with small jittered dots. "
    "Shade the official wind range of each rating behind its dots: EF0 65-85, EF1 86-110, EF2 111-135, "
    "EF3 136-165, EF4 166-200, EF5 above 200.",
    save_path="images/img5-wind-by-rating.png")
```

**Output:**

<img src="images\img5-wind-by-rating.png">

Almost every dot sits inside the shaded range of its rating. The few EF0 dots above the green band are the county records we looked at in the wind check.

#### Chart 3: States with the Most Homes Destroyed

```python
# Chart 3: the ten states with the most homes destroyed
generate_and_run_chart(by_state,
    "a horizontal bar chart of homes_destroyed for each state, largest at the top, with homes_damaged as a "
    "lighter bar next to it, and the number of deaths written as plain text at the end of each row. "
    "Put the legend in the upper right corner, where the bars are short.",
    save_path="images/img6-homes-by-state.png")
```

**Output:**

<img src="images\img6-homes-by-state.png">

The chart shows how different the states are. Georgia's `175` damaged homes stand out, but almost none of them were destroyed, while Mississippi has the most destroyed homes.


## Conclusion

In this article, we used the Claude Message Batches API and GridDB Cloud to turn 1,644 tornado reports into structured data. We stored the reports in GridDB, read them back with SQL and sent them to Claude in one batch with structured outputs, so every answer had the same fields. We then stored the facts in GridDB and checked them against the official columns with SQL joins. When the text gave a rating, it matched the official rating in `91%` of the reports, and `96%` of the extracted winds fell inside the official EF range. The texts also report at least `793` damaged and `104` destroyed homes in 2025, numbers that the official columns do not contain.

The same approach works for any text that sits next to numeric data, such as maintenance logs, customer complaints or other storm types in the same database. You could also run the batch every month on the newest NOAA file and keep adding the facts to GridDB.

The full notebook and the tornado data are available in my [GridDB Blogs repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Extracting%20Tornado%20Damage%20Facts%20with%20Claude%20and%20GridDB) on GitHub. If you get stuck with GridDB, post a Stack Overflow question tagged `griddb`, where our engineers can help.
