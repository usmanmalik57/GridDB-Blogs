Bike share systems have a problem that gets worse every weekday morning. Commuters ride from residential streets to train and ferry stations, so the stations near homes run out of bikes and the stations near transit run out of free docks. In the evening the flow turns around. Operators fix this with vans that move bikes from full stations to empty ones, but they need to know which stations to visit and when. To answer that, you have to check the hourly arrivals and departures of every station, which means dozens of queries against the trip data. You can store the trips in a database like [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) and let an AI model like [Claude](https://platform.claude.com/docs/en/models/overview) run these queries for you.

In this article, we will analyze a month of Citi Bike trips in Jersey City and Hoboken with GridDB Cloud and Claude, the AI model from [Anthropic](https://www.anthropic.com/). We store about 106,000 trips in GridDB and write two small tools: one that lists the stations and one that returns the hourly flow of one station with SQL. Then we ask Claude which stations gain and lose the most bikes during the rush hours. Claude needs to call the flow tool for every one of 96 stations, so we use [programmatic tool calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling): Claude writes a Python script that calls the tools in a loop, and only the final summary goes back into its context. We will run the same question with regular tool calling and compare the tokens, time and cost of the two approaches. We close with three charts that Claude draws from SQL results.


**Prerequisites**:
Please set up the following before you run the notebook:

* GridDB Cloud. GridDB Cloud is sold on the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo), and the free plan is enough to follow along. This [post about the Azure Marketplace listing](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) shows the subscription steps, and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) explains how to add a database user and let your computer connect.
* An API key for Claude. Create it in the [Anthropic console](https://platform.claude.com/).
* A Java runtime plus the JDBC driver jars. Claude's station tools send their SQL through the JDBC driver, a Java library, and the jars are a download on the GridDB Cloud dashboard.

We load the trips with the GridDB Web API and run all queries over JDBC.

Note: The code of this article can be found in my [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Finding%20Rush%20Hour%20Bike%20Shortages%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

This article needs four libraries. `anthropic` is the Claude API client, `python-dotenv` loads the settings in `.env`, and `JPype1` and `jaydebeapi` run the GridDB JDBC driver from Python. The script below installs them.

```
!pip install python-dotenv
!pip install anthropic
!pip install JPype1
!pip install jaydebeapi
```

The following script imports the libraries we use.

```python
import io
import os
import re
import glob
import json
import time
import base64
import zipfile
import urllib.parse

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jpype
import jaydebeapi
import anthropic

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Downloading the Citi Bike Trips

Citi Bike publishes its [trip data](https://citibikenyc.com/system-data) every month. The New York City files are close to 1 GB each, so we use the much smaller file for Jersey City and Hoboken, which are part of the same system. Each row is one trip with its start and end time, the start and end station, the bike type and the rider type.

The script below downloads the September 2026 file, removes the trips without a start or end station, and adds the length of each trip in minutes. It also saves the trips as a compressed CSV file.

```python
TRIPS_URL = "https://s3.amazonaws.com/tripdata/JC-202609-citibike-tripdata.csv.zip"

response = requests.get(TRIPS_URL)
with zipfile.ZipFile(io.BytesIO(response.content)) as z:
    csv_name = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")][0]
    raw = pd.read_csv(z.open(csv_name), parse_dates=["started_at", "ended_at"],
                      dtype={"start_station_id": str, "end_station_id": str})

# A few trips have no start or end station, for example when a bike was not docked.
trips = raw.dropna(subset=["start_station_id", "end_station_id"]).copy()
trips["duration_min"] = ((trips["ended_at"] - trips["started_at"]).dt.total_seconds() / 60).round(2)
trips = trips[["ride_id", "started_at", "ended_at", "start_station_id", "start_station_name",
               "end_station_id", "end_station_name", "rideable_type", "member_casual", "duration_min"]]
trips.to_csv("jc_bike_trips_2026_09.csv.gz", index=False)

print("Trips in the file:", len(raw))
print("Trips with both stations:", len(trips))
print("Start stations:", trips["start_station_id"].nunique(), "| End stations:", trips["end_station_id"].nunique())
trips.head()
```

**Output:**

<img src="images\img1-bike-trips.png">

The file holds `106,628` trips, and `106,295` of them have both stations. The trips start at `108` stations in Jersey City and Hoboken, but they end at `222` stations, because some riders cross the river into Manhattan. The times are New York local times, and we store them as they are.

We also need the location of each station for the map at the end. The following script takes the name and the average latitude and longitude of every start station.

```python
stations = (raw.dropna(subset=["start_station_id"])
               .groupby("start_station_id")
               .agg(name=("start_station_name", "first"), lat=("start_lat", "mean"), lng=("start_lng", "mean"))
               .reset_index()
               .rename(columns={"start_station_id": "station_id"}))
print(len(stations), "stations")
stations.head()
```

**Output:**

```
108 stations
```

Each station has an ID, a name and an average position. IDs that start with `JC` belong to Jersey City and IDs that start with `HB` to Hoboken.


## Storing the Trips in GridDB

The next step is to upload the trips and stations through the GridDB Web API.

### Creating a GridDB Connection

The following script tests the login by calling `checkConnection`, with the Web API URL, username and password taken from `.env`. The `headers` dictionary from this script is used by every Web API request that follows.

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

You should see `200`. If you see `403` instead, add your IP address to the Web API allowlist of your GridDB Cloud database, as the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) describes.

### Creating the Containers

We store the trips in a collection container named `bike_trips` and the stations in `bike_stations`. The script below derives the column types from the pandas DataFrames, so `started_at` and `ended_at` become `TIMESTAMP` columns and `duration_min` becomes `DOUBLE`. The first column of each DataFrame, `ride_id` and `station_id`, is the row key.

```python
# Mapping pandas dtypes to GridDB types
type_mapping = {
    "int64":      "LONG",
    "float64":    "DOUBLE",
    "bool":       "BOOL",
    "datetime64[ns]": "TIMESTAMP",
    "object":     "STRING",
}

def griddb_columns(df):
    return [{"name": col, "type": type_mapping.get(str(dtype), "STRING")}
            for col, dtype in df.dtypes.items()]

url = f"{base_url}/containers"
for name, df in [("bike_trips", trips), ("bike_stations", stations)]:
    payload = json.dumps({
        "container_name": name,
        "container_type": "COLLECTION",
        "rowkey": True,
        "columns": griddb_columns(df)
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{name} - Status Code: {response.status_code}")
    print("   ", [f"{c['name']}:{c['type']}" for c in griddb_columns(df)])
```

**Output:**

```
bike_trips - Status Code: 201
    ['ride_id:STRING', 'started_at:TIMESTAMP', 'ended_at:TIMESTAMP', 'start_station_id:STRING', 'start_station_name:STRING', 'end_station_id:STRING', 'end_station_name:STRING', 'rideable_type:STRING', 'member_casual:STRING', 'duration_min:DOUBLE']
bike_stations - Status Code: 201
    ['station_id:STRING', 'name:STRING', 'lat:DOUBLE', 'lng:DOUBLE']
```

Both containers were created, as the two `201` codes show.

### Inserting the Trips and Stations

The following script converts the timestamps to the ISO 8601 text that GridDB reads, with the milliseconds that the trip data includes. Then `insert_rows` uploads 10,000 rows per request.

```python
def to_griddb_time(series):
    # GridDB reads a TIMESTAMP from an ISO 8601 string that ends in Z.
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z"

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

def insert_rows(container_name, df, batch_size=10000):
    url = f"{base_url}/containers/{container_name}/rows"
    rows = [format_row(row) for row in df.values.tolist()]
    inserted = 0
    for i in range(0, len(rows), batch_size):
        response = requests.put(url, headers=headers, data=json.dumps(rows[i:i + batch_size]))
        if response.status_code != 200:
            print(f"Rows {i} onward failed: {response.status_code} - {response.text}")
            break
        inserted += response.json().get("count", 0)
    print(f"{container_name}: inserted {inserted} / {len(rows)} rows")

trips_upload = trips.copy()
for col in ["started_at", "ended_at"]:
    trips_upload[col] = to_griddb_time(trips_upload[col])
insert_rows("bike_trips", trips_upload)
insert_rows("bike_stations", stations)
```

**Output:**

```
bike_trips: inserted 106295 / 106295 rows
bike_stations: inserted 108 / 108 rows
```

GridDB now holds all `106,295` trips and the `108` stations.


## Querying the Trips with SQL over JDBC

The two tools we write for Claude will run SQL queries through the GridDB JDBC driver. To use the driver with GridDB Cloud:

* Get the driver. The Support page of the dashboard links to a zip with the GridDB Cloud libraries. Its `JDBC` folder holds the jar files, which go into a new `jars` folder beside the notebook.
* Copy the notification provider URL from your cluster's Overview page into `.env` as `azure_provider_url`, along with `azure_cluster_name` and `azure_database`.
* Allow your computer on the GRIDDB ACCESS tab of the Network Access page. JDBC connections are checked against this list, not the Web API list.
* Set `connectionRoute=PUBLIC`, which makes the driver connect through the public endpoint. The code below already includes it.

The GridDB blog has a step-by-step [guide to connecting to GridDB Cloud v3.2 without VNet peering](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) if you need more detail.

### Opening the JDBC Connection

Next, we launch Java with the driver jars, open the connection and define `sql_df`, which returns any query result as a pandas DataFrame. To test the connection, it counts the trips by rider type and bike type and averages their length.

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

summary = sql_df("""
    SELECT member_casual, rideable_type, COUNT(*) AS trips, ROUND(AVG(duration_min), 1) AS avg_minutes
    FROM bike_trips
    GROUP BY member_casual, rideable_type
    ORDER BY trips DESC
""")
print(summary.to_string(index=False))
```

**Output:**

```
member_casual rideable_type  trips  avg_minutes
       member electric_bike  44524          7.5
       member  classic_bike  34084          9.1
       casual electric_bike  18791         10.7
       casual  classic_bike   8896         19.9
```

Members take `74%` of the trips, and most of them ride electric bikes. Casual riders on classic bikes ride the longest, at about `19.9` minutes per trip, more than twice as long as members on electric bikes.

### Writing the Station Queries

These two functions become Claude's tools. Each one runs SQL on GridDB and returns a DataFrame.

* **`list_stations`** returns the stations with at least 100 trips in the month, with their names and trip counts. Stations with fewer trips are too quiet to need a rebalancing van.
* **`station_hourly_flow`** returns 24 rows for one station, one per hour of the day. It counts the departures and arrivals on weekdays and divides them by the number of weekdays in September 2026, which gives the average for one weekday. The `net` column is arrivals minus departures, so a negative value means the station loses bikes in that hour.

Both functions use `EXTRACT`. GridDB writes it with a comma, as in `EXTRACT(HOUR, started_at)`, and `EXTRACT(DAY_OF_WEEK, ...)` returns `0` for Sunday and `6` for Saturday, so `BETWEEN 1 AND 5` keeps Monday to Friday. Since the station ID that Claude sends ends up inside the SQL text, `station_hourly_flow` first checks that the ID contains only letters, digits and dots.

```python
# Monday to Friday in September 2026. EXTRACT(DAY_OF_WEEK, ...) counts Sunday as 0 and Saturday as 6.
WEEKDAYS_IN_MONTH = len(pd.bdate_range("2026-09-01", "2026-09-30"))
VALID_ID = re.compile(r"^[A-Za-z0-9.]+$")

def list_stations(min_trips=100):
    return sql_df(f"""
        SELECT start_station_id AS station_id, start_station_name AS name, COUNT(*) AS trips_started
        FROM bike_trips
        GROUP BY start_station_id, start_station_name
        HAVING COUNT(*) >= {int(min_trips)}
        ORDER BY trips_started DESC
    """)

def station_hourly_flow(station_id):
    if not VALID_ID.match(station_id):
        raise ValueError(f"Unknown station id: {station_id}")
    departures = sql_df(f"""
        SELECT EXTRACT(HOUR, started_at) AS hour, COUNT(*) AS departures
        FROM bike_trips
        WHERE start_station_id = '{station_id}' AND EXTRACT(DAY_OF_WEEK, started_at) BETWEEN 1 AND 5
        GROUP BY hour
    """).set_index("hour")
    arrivals = sql_df(f"""
        SELECT EXTRACT(HOUR, ended_at) AS hour, COUNT(*) AS arrivals
        FROM bike_trips
        WHERE end_station_id = '{station_id}' AND EXTRACT(DAY_OF_WEEK, ended_at) BETWEEN 1 AND 5
        GROUP BY hour
    """).set_index("hour")
    flow = departures.join(arrivals, how="outer").reindex(range(24)).fillna(0) / WEEKDAYS_IN_MONTH
    flow["net"] = flow["arrivals"] - flow["departures"]
    return flow.round(2).reset_index()

print(WEEKDAYS_IN_MONTH, "weekdays in September 2026")
print(len(list_stations()), "stations with at least 100 trips")
station_hourly_flow("JC115").iloc[6:20]
```

**Output:**

```
22 weekdays in September 2026
96 stations with at least 100 trips
```

<img src="images\img2-grove-st-hourly-flow.png">

The table shows the busiest station, Grove St PATH (`JC115`), next to a PATH train station. On an average weekday, about `40` bikes arrive there between 8:00 and 9:00 and fewer than `5` leave, a gain of `35.55` bikes in one hour. In the evening it works the other way: between 17:00 and 18:00 about `40` bikes leave and `11` arrive, a loss of `29.64`.


## Letting Claude Call the Tools from Code

With regular tool calling, Claude asks for one tool call, your code runs it, and the result goes into Claude's context before Claude decides on the next step. For our question, that means 96 flow tables of 24 rows each going into the context, although Claude only needs a few numbers from each table. With programmatic tool calling, Claude writes a Python script that runs in Anthropic's code execution container. When the script calls one of our tools, the request comes back to our code, we run the tool, and the result goes back to the script instead of to Claude. Claude only reads what the script prints at the end.

### Defining the Tools

The tool definitions are the same as for regular tool calling, with one extra field. `allowed_callers` says who may call the tool. `["code_execution_20260120"]` means only code that Claude writes in the code execution tool, and `["direct"]` means Claude itself, as in regular tool calling. The `make_tools` function builds both versions, so we can run the same question both ways. For programmatic calls, it also adds the code execution tool, `code_execution_20260120`.

`run_tool` runs the right function for a tool call and returns the result as JSON text. If something goes wrong, it returns the error as JSON, so Claude's script can handle it.

```python
TOOL_DEFINITIONS = [
    {
        "name": "list_stations",
        "description": "List the bike stations with at least 100 trips this month. Returns JSON rows with "
                       "station_id, name and trips_started.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "station_hourly_flow",
        "description": "For one station, return 24 JSON rows (hour 0 to 23) with the average number of "
                       "departures, arrivals and net change (arrivals minus departures) on a weekday.",
        "input_schema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "description": "A station_id from list_stations"}},
            "required": ["station_id"],
        },
    },
]

def make_tools(programmatic):
    # allowed_callers decides who may call a tool: Claude directly, or code that Claude runs.
    callers = ["code_execution_20260120"] if programmatic else ["direct"]
    tools = [dict(t, allowed_callers=callers) for t in TOOL_DEFINITIONS]
    if programmatic:
        tools = [{"type": "code_execution_20260120", "name": "code_execution"}] + tools
    return tools

def run_tool(name, tool_input):
    try:
        if name == "list_stations":
            result = list_stations()
        else:
            result = station_hourly_flow(tool_input["station_id"])
        return result.to_json(orient="records")
    except Exception as e:
        return json.dumps({"error": str(e)})

print(json.dumps(make_tools(programmatic=True)[:2], indent=2))
```

**Output:**

```
[
  {
    "type": "code_execution_20260120",
    "name": "code_execution"
  },
  {
    "name": "list_stations",
    "description": "List the bike stations with at least 100 trips this month. Returns JSON rows with station_id, name and trips_started.",
    "input_schema": {
      "type": "object",
      "properties": {}
    },
    "allowed_callers": [
      "code_execution_20260120"
    ]
  }
]
```

### Running the Tool Loop

The `ask_with_tools` function sends the question and keeps going until Claude has a final answer. There are a few rules for programmatic calls:

* When Claude's script calls our tool, the response stops with `stop_reason` set to `tool_use`, and the `tool_use` block has a `caller` field that names the script.
* The script waits in a container. We save `response.container.id` and send it with the next request, or the script cannot continue.
* The message with our tool results may only contain `tool_result` blocks.

The function also counts the requests, tool calls and tokens, and keeps every script Claude wrote in `code_written`. The model in this function is Claude Sonnet 4.6. Any other Claude model that supports code execution works too.

```python
client = anthropic.Anthropic()

def ask_with_tools(question, programmatic=True):
    tools = make_tools(programmatic)
    messages = [{"role": "user", "content": question}]
    container = None
    stats = {"mode": "programmatic" if programmatic else "regular", "requests": 0, "tool_calls": 0,
             "input_tokens": 0, "output_tokens": 0}
    code_written = []
    started = time.time()

    while True:
        extra = {"container": container} if container else {}
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=8000,
            tools=tools,
            messages=messages,
            **extra
        )
        stats["requests"] += 1
        stats["input_tokens"] += response.usage.input_tokens
        stats["output_tokens"] += response.usage.output_tokens
        if getattr(response, "container", None):
            container = response.container.id   # the paused code waits in this container
        messages.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.type == "server_tool_use":
                code_written.append(block.input.get("code", ""))

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    stats["tool_calls"] += 1
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": run_tool(block.name, block.input)})
            # A reply to paused code may contain only tool_result blocks.
            messages.append({"role": "user", "content": results})
        elif response.stop_reason == "pause_turn":
            continue
        else:
            break

    stats["seconds"] = round(time.time() - started)
    # Sonnet 4.6 costs $3 per million input tokens and $15 per million output tokens.
    stats["cost_usd"] = round(stats["input_tokens"] / 1e6 * 3 + stats["output_tokens"] / 1e6 * 15, 3)
    answer = "".join(b.text for b in response.content if b.type == "text")
    return answer, stats, code_written
```

### Asking About the Rush Hours

Now we ask our question with programmatic tool calling and print the scripts that Claude wrote. The question explains what a negative and a positive `net` mean. In our first try without this sentence, Claude ranked the stations correctly but sent the van the wrong way, with extra bikes to the stations that fill up in the morning.

```python
QUESTION = (
    "Using the tools, look at every station. The net value is arrivals minus departures, so a station "
    "with a negative net runs out of bikes, and a station with a positive net runs out of free docks. "
    "Which 5 stations lose the most bikes during the weekday morning rush (7:00 to 10:00) and which 5 "
    "gain the most? Do the same for the evening rush (16:00 to 19:00). Then say, for each rush, which "
    "stations a rebalancing van should take bikes from and which stations it should bring them to "
    "before the rush starts. Keep the answer short and use the numbers."
)

answer, programmatic_stats, code_written = ask_with_tools(QUESTION, programmatic=True)
print(programmatic_stats)
print()
print("\n\n# ---- next script ----\n\n".join(code_written))
```

**Output (partial screenshot):**

<img src="images\img3-code-claude-wrote.png">

The run took `3` requests and made `97` tool calls in `120` seconds. Claude's first script called `list_stations`. The second script called `station_hourly_flow` for all 96 stations at once with `asyncio.gather`, so the 96 calls reached our code in a single response. The third script added up the `net` values of the hours 7 to 9 and 16 to 18 for every station and printed the top 5 in each direction. Only these printed lists went back into Claude's context.

The script below prints Claude's answer.

```python
print(answer)
```

**Output (partial screenshot):**

<img src="images\img4-rush-hour-answer.png">

In the morning rush, Grove St PATH gains `72.9` bikes on an average weekday and River St & 1 St gains `47.2`, while residential stations such as Hamilton Park and Liberty Light Rail lose about `11` each. The evening rush is almost a mirror image: Grove St PATH loses `63.9` bikes and Hamilton Park gains `11.0`. So before the morning rush, the van takes bikes from the transit stations to the residential ones, and before the evening rush it brings them back. The Grove St PATH numbers match what we computed for this station in the table above, `24.77 + 35.55 + 12.55 = 72.87`.


## Comparing with Regular Tool Calling

The script below asks the same question again, but this time every tool result goes straight to Claude. Then it puts the statistics of the two runs side by side.

```python
regular_answer, regular_stats, _ = ask_with_tools(QUESTION, programmatic=False)

comparison = pd.DataFrame([programmatic_stats, regular_stats]).set_index("mode")
print(comparison.to_string())
```

**Output:**

```
              requests  tool_calls  input_tokens  output_tokens  seconds  cost_usd
mode                                                                              
programmatic         3          97         15865           1648      120     0.072
regular              3          97         72923           5724      162     0.305
```

Both runs made the same `97` tool calls in `3` requests. In the programmatic run, Claude read `15,865` input tokens, and the run cost `$0.072`. In the regular run, all 96 hourly tables went into Claude's context, which made `72,923` input tokens and a cost of `$0.305`, more than four times as much. The programmatic run was also faster, `120` against `162` seconds, but in both runs most of the time went to the 193 SQL queries on GridDB.


## Visualizing the Results

The charts are drawn by Claude as well. For each chart, `generate_and_run_chart` receives the query result and one sentence about the chart we want. Claude returns matplotlib code, the function takes out the markdown fences, executes the code and keeps the figure in the `images` folder. Because the function remembers the conversation in `chart_history`, later charts follow the style of the earlier ones.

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

#### Chart 1: Net Bikes per Hour at the Busiest Stations

This chart shows the net change per hour at the six stations with the most trips.

```python
# Chart 1: hourly net change at the six busiest stations
os.makedirs("images", exist_ok=True)
busiest = list_stations().head(6)
hourly = pd.concat([station_hourly_flow(s).assign(station=n) for s, n in zip(busiest["station_id"], busiest["name"])])
generate_and_run_chart(hourly[["station", "hour", "net"]],
    "a line chart of net for each hour (0 to 23), one line per station, with a horizontal line at zero, "
    "the y-axis labelled 'Net bikes per weekday (arrivals minus departures)', and "
    "the morning (7-10) and evening (16-19) rush hours shaded.",
    save_path="images/img5-net-per-hour.png")
```

**Output:**

<img src="images\img5-net-per-hour.png">

Grove St PATH has by far the biggest swing, with about `+35` bikes per weekday between 8:00 and 9:00 and about `-30` between 17:00 and 18:00. The 14 St Ferry station is the only one of the six that loses a few bikes in the morning rush.

#### Chart 2: Morning Rush Gains and Losses on a Map

For the map, two SQL queries count the departures and arrivals of every station between 7:00 and 10:00 on weekdays. We join them with the station locations from `bike_stations` and plot each station by its latitude and longitude.

```python
# Chart 2: net change of every station during the weekday morning rush
weekday = "EXTRACT(DAY_OF_WEEK, {col}) BETWEEN 1 AND 5"
morning_out = sql_df(f"""
    SELECT start_station_id AS station_id, COUNT(*) AS departures FROM bike_trips
    WHERE EXTRACT(HOUR, started_at) BETWEEN 7 AND 9 AND {weekday.format(col='started_at')}
    GROUP BY start_station_id
""")
morning_in = sql_df(f"""
    SELECT end_station_id AS station_id, COUNT(*) AS arrivals FROM bike_trips
    WHERE EXTRACT(HOUR, ended_at) BETWEEN 7 AND 9 AND {weekday.format(col='ended_at')}
    GROUP BY end_station_id
""")
station_map = (sql_df("SELECT station_id, name, lat, lng FROM bike_stations")
               .merge(morning_out, on="station_id", how="left")
               .merge(morning_in, on="station_id", how="left")
               .fillna({"departures": 0, "arrivals": 0}))
station_map["net_per_weekday"] = ((station_map["arrivals"] - station_map["departures"]) / WEEKDAYS_IN_MONTH).round(1)
generate_and_run_chart(station_map[["name", "lat", "lng", "net_per_weekday"]],
    "a scatter map of the stations using lng on the x-axis and lat on the y-axis (equal aspect). Color each "
    "station by net_per_weekday with a diverging colormap centered on zero (red = loses bikes, blue = gains), "
    "size the dots by the absolute value, and label the 3 biggest gainers and the 3 biggest losers by name, "
    "with each label moved away from its dot so that no two labels overlap. Keep every label inside the plot "
    "area: put the labels of stations near the right edge to the left of their dot.",
    save_path="images/img6-morning-rush-map.png")
```

**Output:**

<img src="images\img6-morning-rush-map.png">

The stations that gain bikes in the morning, the blue dots, sit next to the PATH stations: Grove St PATH, River St & 1 St near the Hoboken terminal, and Bergen Ave & Sip Ave. The red dots that lose bikes are spread across the residential streets around them, such as Hamilton Park, Liberty Light Rail and 12 St & Sinatra Dr N.

#### Chart 3: Programmatic and Regular Tool Calling Side by Side

```python
# Chart 3: tokens, time and cost of the two runs
chart3 = comparison[["tool_calls", "input_tokens", "output_tokens", "seconds", "cost_usd"]].reset_index()
generate_and_run_chart(chart3,
    "three side-by-side bar charts (subplots) comparing the two modes: total tokens (input + output, stacked), "
    "seconds, and cost_usd. Write the value on top of each bar.",
    save_path="images/img7-tool-calling-comparison.png")
```

**Output:**

<img src="images\img7-tool-calling-comparison.png">

The programmatic run used `17,513` tokens in total, against `78,647` for the regular run, which is about 78% fewer, and its cost dropped from `$0.305` to `$0.072`.


## Conclusion

In this article, we stored a month of Citi Bike trips in GridDB Cloud and gave Claude two tools that query them with SQL over JDBC. With programmatic tool calling, Claude wrote a script that checked all 96 busy stations and returned only the rush hour summary. Grove St PATH gains about 73 bikes on an average weekday morning and loses about 64 in the evening, so it is the first stop for a rebalancing van. Programmatic tool calling made the same 97 tool calls as regular tool calling with less than a quarter of the input tokens and the cost.

Programmatic tool calling helps whenever a question needs many similar tool calls and only a small part of each result matters. You could use the same tools for the whole New York system, compare weekdays with weekends, or add a tool that returns the number of docks at each station so Claude can tell how full a station really gets.

You will find the notebook and the trip data in my [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Finding%20Rush%20Hour%20Bike%20Shortages%20with%20Claude%20and%20GridDB). Questions about GridDB are welcome on Stack Overflow. Tag them `griddb` and our engineers will take a look.
