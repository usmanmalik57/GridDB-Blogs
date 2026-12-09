A data center server reports dozens of metrics every minute, such as CPU load, memory, disk activity and network traffic. When one of these servers runs into trouble, an engineer has to work out which server is affected, which metrics changed and when the problem started. With a few servers and a few dozen metrics each, that already means hundreds of charts to look through, and fixed alert thresholds either miss slow problems or fire on normal daily peaks. You can use an AI agent for this first round of checking. The agent reads the monitoring data stored in [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/), decides what looks wrong, and writes an incident report that an engineer can review.

In this article, we will build an autonomous server monitoring agent with the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) from [Anthropic](https://www.anthropic.com/) and GridDB Cloud. We will store 16 days of minute-by-minute readings from 8 servers in the Server Machine Dataset in GridDB time series containers. The agent will check the data one 6-hour window at a time, the way an on-call engineer checks in a few times a day. It gets two tools: one that compares every metric with the previous three days, and one that runs SQL queries for a closer look. The agent returns structured incident reports, and we store them back in GridDB. Since the dataset marks every real incident, we can then measure with SQL how many incidents the agent found and how many false alarms it raised. Finally, we will use Claude to draw charts of the results.


**Prerequisites**:
To run the code, you need:

* A GridDB Cloud database. GridDB Cloud is listed on the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo), and its free plan is enough for this article. The [Azure Marketplace sign-up post](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) explains the subscription, and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) shows you how to make a database user and allow connections from your computer.
* An [Anthropic API key](https://platform.claude.com/) from the Anthropic console. The agent and the charts both call Claude with this key.
* Java and the GridDB JDBC jar files. The agent's tools query GridDB through the JDBC driver, which runs on Java. We cover the jar files in the JDBC section.

We write the readings to GridDB with the Web API and read them with SQL through JDBC. The agent uses the same JDBC connection for its queries.

Note: The full code for this article is in my [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Building%20a%20Server%20Monitoring%20Agent%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

The following commands install what we need for this article. The `claude-agent-sdk` package contains the Claude Agent SDK, and it comes with the Claude Code runtime that the SDK uses, so there is nothing else to set up. We use the `anthropic` package to draw the charts at the end. `JPype1` and `jaydebeapi` let us use the GridDB JDBC driver from Python, and `python-dotenv` loads the credentials from the `.env` file.

```
!pip install python-dotenv
!pip install anthropic
!pip install claude-agent-sdk
!pip install JPype1
!pip install jaydebeapi
```

The script below imports the libraries.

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
from claude_agent_sdk import (query, ClaudeAgentOptions, tool, create_sdk_mcp_server,
                              AssistantMessage, TextBlock, ToolUseBlock, ResultMessage)

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Importing the Server Machine Dataset

We use the [Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly) (SMD), which the authors of the OmniAnomaly paper collected from 28 servers at a large internet company over five weeks. Each server reports 38 metrics once a minute. The dataset hides the real metric names and scales every metric to a value between 0 and 1. The data of each server is split into two halves, and the second half comes with labels that mark every incident.

We take the second half of the eight servers in group 1, `machine-1-1` to `machine-1-8`. SMD has no dates, so the script below gives each reading a timestamp, one minute after the previous one, starting on March 1, 2019. We call the metrics `m01` to `m38`. The script also saves the readings to a CSV file.

```python
BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
SERVERS = [f"machine-1-{i}" for i in range(1, 9)]
METRICS = [f"m{i:02d}" for i in range(1, 39)]

# SMD has no dates, so we give every reading a timestamp, one minute apart.
TEST_START = pd.Timestamp("2019-03-01")

frames = []
for server in SERVERS:
    df = pd.read_csv(f"{BASE_URL}/test/{server}.txt", header=None, names=METRICS)
    df.insert(0, "ts", TEST_START + pd.to_timedelta(np.arange(len(df)), unit="min"))
    df.insert(0, "server", server)
    frames.append(df)

metrics = pd.concat(frames, ignore_index=True)
metrics.to_csv("smd_group1_metrics.csv.gz", index=False)

print("Shape:", metrics.shape)
metrics.head()
```

**Output:**

<img src="images\img1-server-metrics.png">

The DataFrame holds `194,374` readings in `40` columns: the server name, the timestamp and the 38 metrics. `machine-1-1` has `28,479` readings, which is about 19.8 days. The other seven servers have about `23,700` readings each, or 16.5 days.

### Reading the Labelled Incidents

The labels are in the `interpretation_label` folder of the dataset. Each line holds the first and last minute of an incident and the metrics involved, for example `15849-16368:1,9,10,12`. The following script turns these lines into a DataFrame with a start time, an end time, the length in minutes and the metric names. The agent never sees these labels. We only use them at the end to score its reports.

```python
labels = []
for server in SERVERS:
    lines = requests.get(f"{BASE_URL}/interpretation_label/{server}.txt").text.split()
    for line in lines:
        span, dims = line.split(":")
        first, last = map(int, span.split("-"))
        labels.append({
            "server": server,
            "start_ts": TEST_START + pd.Timedelta(minutes=first),
            "end_ts": TEST_START + pd.Timedelta(minutes=last),
            "minutes": last - first + 1,
            "metrics": ",".join(f"m{int(d):02d}" for d in dims.split(",")),
        })

labelled = pd.DataFrame(labels).sort_values(["start_ts", "server"]).reset_index(drop=True)
labelled.insert(0, "incident_id", np.arange(1, len(labelled) + 1, dtype="int64"))
labelled.to_csv("smd_group1_incidents.csv", index=False)

# The agent will watch these three days.
PERIOD_START, PERIOD_END = pd.Timestamp("2019-03-11"), pd.Timestamp("2019-03-14")
in_period = labelled[(labelled["start_ts"] < PERIOD_END) & (labelled["end_ts"] >= PERIOD_START)]

print("Labelled incidents in the test half:", len(labelled))
print("Labelled incidents between March 11 and 14:", len(in_period))
print(in_period.groupby("server").size().to_string())
in_period.head()
```

**Output:**

```
Labelled incidents in the test half: 111
Labelled incidents between March 11 and 14: 31
server
machine-1-1    3
machine-1-2    4
machine-1-3    3
machine-1-4    4
machine-1-5    1
machine-1-6    9
machine-1-7    3
machine-1-8    4
```

<img src="images\img2-labelled-incidents.png">

The eight servers have `111` labelled incidents in total. We let the agent watch the three days from March 11 to March 14, which contain `31` of them. `machine-1-6` has the most incidents in this period with `9`, while `machine-1-5` has only `1`. The incidents are very different in length: the shortest lasts `4` minutes and the longest more than two days.


## Storing the Metrics in GridDB

Next, we load the readings and the labels into GridDB Cloud through the Web API.

### Creating a GridDB Connection

The following script sends a test request to the `checkConnection` endpoint. It reads the Web API URL and the database login from the `.env` file and builds the request headers that every later Web API call reuses.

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

A `200` means the database accepted the request. If you get `401`, check the username and password. If you get `403`, your IP address is probably not on the allowed list yet, and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) shows where to add it.

### Creating the Containers

Each server gets its own time series container. In a time series container, the timestamp is the row key, and GridDB keeps the rows in time order, which suits metric readings. We also need two collection containers: `labelled_incidents` for the labels and `agent_incidents` for the reports the agent writes. The agent can read its own earlier reports from `agent_incidents`, so this container is also its memory from one window to the next.

The script below works out the GridDB column types from the pandas data types. The container name for each server comes from the `table_name` function, so `machine-1-3` is stored in `server_1_3`.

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

def table_name(server):
    # machine-1-3 is stored in the container server_1_3
    return "server_" + server.split("-", 1)[1].replace("-", "_")

server_columns = griddb_columns(metrics.drop(columns="server"))
label_columns = griddb_columns(labelled)

print("Server containers:", [f"{c['name']}:{c['type']}" for c in server_columns[:4]], "...", len(server_columns), "columns")
print("labelled_incidents:", [f"{c['name']}:{c['type']}" for c in label_columns])
```

**Output:**

```
Server containers: ['ts:TIMESTAMP', 'm01:DOUBLE', 'm02:DOUBLE', 'm03:DOUBLE'] ... 39 columns
labelled_incidents: ['incident_id:LONG', 'server:STRING', 'start_ts:TIMESTAMP', 'end_ts:TIMESTAMP', 'minutes:LONG', 'metrics:STRING']
```

Each server container has `39` columns: the `ts` row key as `TIMESTAMP` and the 38 metrics as `DOUBLE`. In `labelled_incidents`, the start and end times are `TIMESTAMP` columns and the metric list is a `STRING`.

The following script creates the eight server containers and the two collections.

```python
url = f"{base_url}/containers"

def create_container(name, container_type, columns):
    payload = json.dumps({
        "container_name": name,
        "container_type": container_type,
        "rowkey": True,
        "columns": columns
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{name} ({container_type}) - Status Code: {response.status_code}")

for server in SERVERS:
    create_container(table_name(server), "TIME_SERIES", server_columns)

create_container("labelled_incidents", "COLLECTION", label_columns)

# The agent writes its reports here, and reads them back in later windows.
report_columns = [
    {"name": "report_id", "type": "LONG"},
    {"name": "window_start", "type": "TIMESTAMP"},
    {"name": "server", "type": "STRING"},
    {"name": "start_ts", "type": "TIMESTAMP"},
    {"name": "end_ts", "type": "TIMESTAMP"},
    {"name": "severity", "type": "STRING"},
    {"name": "metrics", "type": "STRING"},
    {"name": "summary", "type": "STRING"},
]
create_container("agent_incidents", "COLLECTION", report_columns)
```

**Output:**

```
server_1_1 (TIME_SERIES) - Status Code: 201
server_1_2 (TIME_SERIES) - Status Code: 201
server_1_3 (TIME_SERIES) - Status Code: 201
server_1_4 (TIME_SERIES) - Status Code: 201
server_1_5 (TIME_SERIES) - Status Code: 201
server_1_6 (TIME_SERIES) - Status Code: 201
server_1_7 (TIME_SERIES) - Status Code: 201
server_1_8 (TIME_SERIES) - Status Code: 201
labelled_incidents (COLLECTION) - Status Code: 201
agent_incidents (COLLECTION) - Status Code: 201
```

All ten containers return `201`, so the eight time series containers and the two collections exist.

### Inserting the Metrics and the Labels

Now we can upload the data. GridDB expects timestamps as ISO 8601 text that ends in `Z`, so `to_griddb_time` converts them first. The `insert_rows` function sends 10,000 rows per request. Sending one request per row would take a very long time with almost 200,000 readings, and every request counts toward your GridDB Cloud usage.

```python
def to_griddb_time(series):
    # GridDB reads a TIMESTAMP from an ISO 8601 string that ends in Z.
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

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

for server in SERVERS:
    df = metrics[metrics["server"] == server].drop(columns="server").copy()
    df["ts"] = to_griddb_time(df["ts"])
    insert_rows(table_name(server), df)

labels_upload = labelled.copy()
for col in ["start_ts", "end_ts"]:
    labels_upload[col] = to_griddb_time(labels_upload[col])
insert_rows("labelled_incidents", labels_upload)
```

**Output:**

```
server_1_1: inserted 28479 / 28479 rows
server_1_2: inserted 23694 / 23694 rows
server_1_3: inserted 23703 / 23703 rows
server_1_4: inserted 23707 / 23707 rows
server_1_5: inserted 23706 / 23706 rows
server_1_6: inserted 23689 / 23689 rows
server_1_7: inserted 23697 / 23697 rows
server_1_8: inserted 23699 / 23699 rows
labelled_incidents: inserted 111 / 111 rows
```

GridDB now holds all `194,374` readings and the `111` labels, and every count it reports matches the rows we uploaded.


## Querying the Metrics with SQL over JDBC

From here on we read the data with SQL through the GridDB JDBC driver. Before the first connection, you need to prepare four things:

* **The driver jars.** Download the GridDB Cloud library and plugin bundle from the Support page of your dashboard. Copy the jars in its `JDBC` folder into a folder named `jars`, next to the notebook.
* **The notification provider URL.** You can copy it from the Overview page of your cluster. Store it in `.env` as `azure_provider_url`, together with the cluster name (`azure_cluster_name`) and the database name (`azure_database`).
* **The public route.** The JDBC URL needs `connectionRoute=PUBLIC`, or the driver will try to reach the cluster through its internal network.
* **Your IP address on the GRIDDB ACCESS tab.** JDBC uses a separate allowed list from the Web API. Open Network Access in the dashboard and add your IP address on the GRIDDB ACCESS tab as well.

For a longer walkthrough, read how to [connect to GridDB Cloud v3.2 without a VPN](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) and how to [use JayDeBeApi with GridDB](https://griddb.net/en/blog/using-python-to-interface-with-griddb-via-jdbc-with-jaydebeapi/).

### Opening the JDBC Connection

The following script starts Java with the driver jars, opens the connection and defines `sql_df`, a small function that runs a query and returns a pandas DataFrame. We start Java in UTC, so the timestamps come back the same way we stored them. To test the connection, the loop counts the rows in every server container and shows the first and last timestamp.

```python
# The GridDB JDBC driver is a set of jar files from the GridDB Cloud dashboard.
# The two call-logging jars need an extra logging library, so we leave them out.
jars = [j for j in glob.glob(os.path.join("jars", "*.jar")) if "call-logging" not in j]

cluster = os.environ.get("azure_cluster_name")
database = os.environ.get("azure_database")
provider = os.environ.get("azure_provider_url")

# Java runs in UTC so the timestamps come back exactly as we stored them.
if not jpype.isJVMStarted():
    jpype.startJVM(jpype.getDefaultJVMPath(), "-Duser.timezone=UTC", classpath=jars)

# The provider URL has its own query string, so we URL encode it.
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
    # Text and timestamp values come back as Java objects, so we turn them into Python strings.
    data = [[(None if v is None else v if isinstance(v, (int, float)) else str(v))
             for v in row] for row in cur.fetchall()]
    cur.close()
    return pd.DataFrame(data, columns=cols)

for server in SERVERS:
    row = sql_df(f"SELECT COUNT(*) AS n, MIN(ts) AS first_ts, MAX(ts) AS last_ts FROM {table_name(server)}").iloc[0]
    print(table_name(server), row["n"], row["first_ts"], row["last_ts"])
print("labelled_incidents", sql_df("SELECT COUNT(*) AS n FROM labelled_incidents")["n"][0])
```

**Output:**

```
server_1_1 28479 2019-03-01 00:00:00 2019-03-20 18:38:00
server_1_2 23694 2019-03-01 00:00:00 2019-03-17 10:53:00
server_1_3 23703 2019-03-01 00:00:00 2019-03-17 11:02:00
server_1_4 23707 2019-03-01 00:00:00 2019-03-17 11:06:00
server_1_5 23706 2019-03-01 00:00:00 2019-03-17 11:05:00
server_1_6 23689 2019-03-01 00:00:00 2019-03-17 10:48:00
server_1_7 23697 2019-03-01 00:00:00 2019-03-17 10:56:00
server_1_8 23699 2019-03-01 00:00:00 2019-03-17 10:58:00
labelled_incidents 111
```

Every container returns the number of readings we uploaded, and all eight servers start at midnight on March 1. JDBC reads the same data that the Web API wrote.

### Looking at an Incident with SQL

Before we build the agent, let's look at what an incident looks like. The labels show an incident on `machine-1-1` that starts at 18:43 on March 12. The query below uses `GROUP BY RANGE(ts) EVERY(10, MINUTE)`, a GridDB clause that splits a time range into equal buckets, to average four of the labelled metrics in 10-minute steps. The `WHERE` clause has to limit `ts` to a time range so GridDB knows where the buckets start and end. The `ts_sql` function writes a pandas time as a GridDB `TIMESTAMP` value. Note that the averages are named `avg_m09` and so on. GridDB rejects a query in which a result column has the same name as a table column, with the error `Multiple column matched`.

```python
def ts_sql(t):
    return f"TIMESTAMP('{pd.Timestamp(t):%Y-%m-%dT%H:%M:%S}Z')"

incident_view = sql_df(f"""
    SELECT ts, ROUND(AVG(m09), 3) AS avg_m09, ROUND(AVG(m12), 3) AS avg_m12,
           ROUND(AVG(m13), 3) AS avg_m13, ROUND(AVG(m14), 3) AS avg_m14
    FROM server_1_1
    WHERE ts >= {ts_sql('2019-03-12 18:00')} AND ts < {ts_sql('2019-03-12 19:30')}
    GROUP BY RANGE(ts) EVERY(10, MINUTE)
""")
print(incident_view.to_string(index=False))
```

**Output:**

```
                 ts  avg_m09  avg_m12  avg_m13  avg_m14
2019-03-12 18:00:00    0.015    0.047    0.014    0.040
2019-03-12 18:10:00    0.013    0.041    0.012    0.032
2019-03-12 18:20:00    0.011    0.046    0.008    0.029
2019-03-12 18:30:00    0.010    0.039    0.008    0.027
2019-03-12 18:40:00    0.187    0.149    0.158    0.225
2019-03-12 18:50:00    0.030    0.265    0.167    0.057
2019-03-12 19:00:00    0.013    0.085    0.025    0.037
2019-03-12 19:10:00    0.010    0.049    0.011    0.032
2019-03-12 19:20:00    0.008    0.038    0.010    0.036
```

Until 18:40, the four metrics stay low, with `m09` around `0.01`. In the 18:40 bucket, `m09` jumps to `0.187` and `m14` to `0.225`, and `m12` keeps rising to `0.265` in the next bucket before everything drops back. This is the kind of change the agent has to find, but across 8 servers and 38 metrics at once.


## Building the Monitoring Agent

The Claude Agent SDK gives you the same agent loop that runs Claude Code, as a Python library. You pass it a prompt, a system prompt and a set of tools, and it keeps calling Claude and the tools until the task is finished. Claude Code normally comes with tools for reading files and running shell commands. We switch all of those off and give the agent only two tools of our own. Both run inside the notebook and query GridDB through JDBC.

### Creating the Screening Tool

Each 6-hour window has 8 servers times 38 metrics, which is 304 time series. If the agent had to look at all of them with its own queries, it would spend most of its time finding out where to look. The `screen_window` function does this first pass with two SQL queries per server:

* **The normal range.** The first query uses `AVG` and `STDDEV` to get the average and standard deviation of every metric over the three days before the window. We set the upper limit of each metric to the average plus 4 standard deviations, and at least `0.04` above the average for metrics that hardly move.
* **Minutes above the limit.** The second query counts, for every metric, how many minutes in the window went above the limit, and when the first and last of them happened. The same query also counts the minutes above the limit in the same six hours one day earlier. A metric that also crossed the limit yesterday at the same time is probably a daily pattern, such as a nightly backup.

The function returns one row per metric that stayed above its limit for at least 3 minutes, and a list of the servers with nothing flagged. The script below runs it on the first window, from midnight to 6:00 on March 11.

```python
def screen_window(start, end, k=4, min_minutes=3):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    day = pd.Timedelta(days=1)
    flagged, quiet = [], []
    for server in SERVERS:
        table = table_name(server)

        # 1. The normal range of every metric over the previous 3 days
        stats = ", ".join(f"AVG({m}) AS {m}_avg, STDDEV({m}) AS {m}_sd" for m in METRICS)
        base = sql_df(f"SELECT {stats} FROM {table} "
                      f"WHERE ts >= {ts_sql(start - 3 * day)} AND ts < {ts_sql(start)}").iloc[0]
        limit = {m: base[f"{m}_avg"] + k * max(base[f"{m}_sd"], 0.01) for m in METRICS}

        # 2. Minutes above that range in the window, and in the same hours one day earlier
        in_window = f"ts >= {ts_sql(start)}"
        counts = ", ".join(
            f"SUM(CASE WHEN {in_window} AND {m} > {limit[m]:.6f} THEN 1 ELSE 0 END) AS {m}_n, "
            f"SUM(CASE WHEN ts < {ts_sql(end - day)} AND {m} > {limit[m]:.6f} THEN 1 ELSE 0 END) AS {m}_yday, "
            f"MIN(CASE WHEN {in_window} AND {m} > {limit[m]:.6f} THEN ts END) AS {m}_first, "
            f"MAX(CASE WHEN {in_window} AND {m} > {limit[m]:.6f} THEN ts END) AS {m}_last, "
            f"MAX(CASE WHEN {in_window} THEN {m} END) AS {m}_max"
            for m in METRICS)
        win = sql_df(f"SELECT {counts} FROM {table} "
                     f"WHERE (ts >= {ts_sql(start - day)} AND ts < {ts_sql(end - day)}) "
                     f"OR (ts >= {ts_sql(start)} AND ts < {ts_sql(end)})").iloc[0]

        hits = 0
        for m in METRICS:
            if (win[f"{m}_n"] or 0) >= min_minutes:
                hits += 1
                flagged.append({
                    "server": server, "metric": m,
                    "minutes_above": int(win[f"{m}_n"]),
                    "first_above": str(win[f"{m}_first"])[11:16],
                    "last_above": str(win[f"{m}_last"])[11:16],
                    "window_max": round(win[f"{m}_max"], 3),
                    "normal_avg": round(base[f"{m}_avg"], 3),
                    "upper_limit": round(limit[m], 3),
                    "minutes_above_yesterday": int(win[f"{m}_yday"] or 0),
                })
        if hits == 0:
            quiet.append(server)
    return pd.DataFrame(flagged), quiet

t0 = time.time()
screen, quiet = screen_window("2019-03-11 00:00", "2019-03-11 06:00")
print(f"Screened 8 servers in {time.time() - t0:.1f} seconds")
print("Servers with nothing flagged:", quiet)
print(screen.to_string(index=False))
```

**Output:**

```
Screened 8 servers in 9.4 seconds
Servers with nothing flagged: ['machine-1-3', 'machine-1-4']
     server metric  minutes_above first_above last_above  window_max  normal_avg  upper_limit  minutes_above_yesterday
machine-1-1    m11              6       00:40      05:24       0.384       0.152        0.309                        5
machine-1-1    m16              6       00:40      05:24       0.396       0.168        0.323                        5
machine-1-2    m01              6       00:27      03:45       0.890       0.235        0.759                        4
machine-1-2    m02              9       00:27      03:46       0.793       0.115        0.431                        7
machine-1-2    m03              3       00:30      03:46       0.554       0.134        0.451                        4
machine-1-2    m07             12       00:34      03:46       0.836       0.247        0.685                       15
machine-1-2    m09              3       00:45      03:42       0.060       0.001        0.042                        4
machine-1-2    m10             11       00:39      03:56       0.157       0.003        0.079                       11
machine-1-2    m11             13       00:39      03:57       0.290       0.003        0.093                       17
machine-1-2    m12              8       00:30      03:46       0.296       0.020        0.183                        7
...
```

The screen flags `39` metrics on six of the eight servers, and only `machine-1-3` and `machine-1-4` are quiet. Some flags look like real problems. On `machine-1-5`, eight metrics jump from 02:01, and `m01` reaches `1.000` against a normal average of `0.018`, with no such minutes on the previous day. Others look like normal activity. On `machine-1-2`, `m07` spent `12` minutes above its limit, but it also did that for `15` minutes in the same hours the day before. Telling these two cases apart is the agent's job.

### Giving the Agent Its Tools

The Agent SDK runs custom tools as an MCP server inside your Python process. The `@tool` decorator turns an async Python function into a tool, with a name, a description for Claude and the input fields. The `create_sdk_mcp_server` function then groups the tools into one server that we pass to the agent.

* **`screen_window`** calls the function from the previous step and returns the flagged metrics as CSV text.
* **`run_sql`** runs a query that Claude writes and returns at most 200 rows. It only accepts `SELECT` statements, and it refuses any query on `labelled_incidents`, so the agent cannot look at the answers.

Both tools add an entry to `tool_log`, which we use to count the tool calls of each run.

```python
tool_log = []

@tool("screen_window",
      "Compare every metric of every server in a time window with the previous 3 days. Returns one row "
      "for each metric that stayed above its normal range (3-day average + 4 standard deviations) for "
      "at least 3 minutes. Times are UTC, format YYYY-MM-DDTHH:MM:SS.",
      {"start": str, "end": str})
async def screen_window_tool(args):
    tool_log.append({"tool": "screen_window", "input": f"{args['start']} to {args['end']}"})
    flagged, quiet = screen_window(args["start"], args["end"])
    text = flagged.to_csv(index=False) if len(flagged) else "No metric left its normal range.\n"
    text += "Servers with nothing flagged: " + (", ".join(quiet) or "none")
    return {"content": [{"type": "text", "text": text}]}

@tool("run_sql",
      "Run one read-only SELECT query on the GridDB monitoring database. Returns at most 200 rows as CSV.",
      {"query": str})
async def run_sql_tool(args):
    sql = args["query"].strip().rstrip(";")
    tool_log.append({"tool": "run_sql", "input": sql})
    if not sql.lower().startswith("select"):
        return {"content": [{"type": "text", "text": "Only SELECT queries are allowed."}], "is_error": True}
    if "labelled_incidents" in sql.lower():
        return {"content": [{"type": "text", "text": "This container is not available."}], "is_error": True}
    try:
        df = sql_df(sql)
    except Exception as e:
        return {"content": [{"type": "text", "text": f"SQL error: {e}"}], "is_error": True}
    note = f"\n(showing 200 of {len(df)} rows)" if len(df) > 200 else ""
    return {"content": [{"type": "text", "text": df.head(200).to_csv(index=False, float_format="%.4g") + note}]}

griddb_server = create_sdk_mcp_server(name="griddb", tools=[screen_window_tool, run_sql_tool])
print("Tools ready:", [t.name for t in [screen_window_tool, run_sql_tool]])
```

**Output:**

```
Tools ready: ['screen_window', 'run_sql']]
```

### Writing the Agent Instructions

The system prompt tells the agent what the data looks like, which tools it has, how to tell an incident from a daily pattern, and a few rules of GridDB SQL, such as writing time values as `TIMESTAMP('2019-03-11T06:00:00Z')`, how `GROUP BY RANGE` works, and the naming rule from the incident query above. It also gives a clear rule for splitting incidents: two problems on the same server with more than 30 quiet minutes between them count as two incidents.

`REPORT_SCHEMA` is a JSON schema for the final answer. When you pass it as `output_format`, the agent has to finish with a JSON object that matches the schema, so the notebook can store the reports without parsing free text. Each incident has a server, a start and end time, the metrics involved, a severity and a short summary.

The `ClaudeAgentOptions` object brings everything together:

* `tools=[]` turns off the built-in Claude Code tools, and `allowed_tools` lets the agent call our two tools without asking for permission.
* `setting_sources=[]` stops the SDK from loading any Claude Code settings from your computer, so the agent behaves the same on every machine.
* `effort="medium"` keeps each window at a few minutes. In our tests, a window at the default high effort took up to 9 minutes.
* `max_turns` and `max_budget_usd` stop a run that goes on for too long or costs too much.

The agent runs on Claude Sonnet 4.6. To try another Claude model, change the `model` value.

```python
SYSTEM_PROMPT = """You are an on-call site reliability engineer for a group of 8 servers, machine-1-1 to machine-1-8.

DATA
The monitoring data is in GridDB. Each server has its own time series container: server_1_1, server_1_2, ..., server_1_8.
The container server_1_3 holds the data of machine-1-3. Each row is one minute:
- ts: the minute (TIMESTAMP, UTC)
- m01 to m38: 38 metrics such as CPU, memory, disk and network usage. The real metric names are hidden,
  and every metric is scaled to the range 0 to 1 for each server.
The data starts on 2019-03-01. The container agent_incidents holds the incidents you reported in earlier
windows (server, start_ts, end_ts, metrics, severity, summary).

TOOLS
- screen_window compares every metric in a window with the previous 3 days and lists the metrics that went
  above their normal range. Call it once at the start.
- run_sql runs one read-only SELECT query and returns at most 200 rows as CSV. Aggregate and select only
  the columns you need.

YOUR JOB
You check one 6-hour window at a time.
1. Call screen_window for the window.
2. Go through the flagged servers. A flag is not an incident yet. Check it with run_sql:
   - A metric that is high at the same time every day is a daily pattern, not an incident. The
     minutes_above_yesterday column and a look at the same hours on the previous days tell you this.
   - Find the minute the problem started and the minute it ended.
   - Metrics that move together on the same server belong to the same incident.
3. Report every incident you can back up with numbers. An incident is a period of at least 3 minutes in
   which one or more metrics are clearly outside their normal range. Two problems on the same server with a
   quiet gap of more than 30 minutes between them are two incidents.

GRIDDB SQL NOTES
- Write times as TIMESTAMP('2019-03-11T06:00:00Z').
- Average into time buckets with GROUP BY RANGE(ts) EVERY(10, MINUTE). The WHERE clause must limit ts
  to a time range, and the SELECT list must start with ts. Example:
  SELECT ts, AVG(m12) FROM server_1_3
  WHERE ts >= TIMESTAMP('2019-03-11T00:00:00Z') AND ts < TIMESTAMP('2019-03-11T06:00:00Z')
  GROUP BY RANGE(ts) EVERY(10, MINUTE)
- Never give a result column the same name as a table column. Write AVG(m12) AS avg_m12, not AVG(m12) AS m12,
  because GridDB rejects the query with "Multiple column matched".

REPORT
For every incident give the server (for example machine-1-3), start and end (YYYY-MM-DDTHH:MM:SS, inside
the window), the metrics involved (for example ["m09", "m12"]), a severity (low, medium or high), and a one
or two sentence summary with the numbers that convinced you. If an incident is still going on at the end of
the window, use the window end as its end. If the window is quiet, return an empty list."""

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["incidents"],
    "properties": {"incidents": {"type": "array", "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["server", "start", "end", "metrics", "severity", "summary"],
        "properties": {
            "server": {"type": "string"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "metrics": {"type": "array", "items": {"type": "string"}},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "summary": {"type": "string"},
        },
    }}},
}

options = ClaudeAgentOptions(
    model="claude-sonnet-4-6",
    effort="medium",
    system_prompt=SYSTEM_PROMPT,
    mcp_servers={"griddb": griddb_server},
    tools=[],                      # no built-in Claude Code tools such as Bash or Read
    allowed_tools=["mcp__griddb__screen_window", "mcp__griddb__run_sql"],
    setting_sources=[],            # ignore any local Claude Code settings
    output_format={"type": "json_schema", "schema": REPORT_SCHEMA},
    max_turns=60,
    max_budget_usd=2.0,
)
print("Agent configured with", len(options.allowed_tools), "tools")
```

**Output:**

```
Agent configured with 2 tools
```

### Running the Agent on One Window

The `check_window` function runs the agent on one window. The SDK's `query` function returns the messages of the run as they happen. We print every tool call and every short note from the agent, and take the incidents and the cost from the final `ResultMessage`. Since `query` is asynchronous, we call `check_window` with `await`, which works directly in a Jupyter cell.

```python
async def check_window(start, end, show_steps=True):
    tool_log.clear()
    started = time.time()
    report, cost = [], 0.0
    prompt = f"Check the window from {pd.Timestamp(start):%Y-%m-%dT%H:%M:%S} to {pd.Timestamp(end):%Y-%m-%dT%H:%M:%S} (UTC)."
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage) and show_steps:
            for block in message.content:
                if isinstance(block, ToolUseBlock) and block.name.startswith("mcp__griddb__"):
                    detail = json.dumps(block.input) if "screen" in block.name else block.input["query"]
                    print(f"[{block.name.split('__')[-1]}] {' '.join(detail.split())[:160]}")
                elif isinstance(block, TextBlock) and block.text.strip():
                    print("Agent:", " ".join(block.text.split())[:300])
        elif isinstance(message, ResultMessage):
            cost = message.total_cost_usd or 0.0
            report = (message.structured_output or {}).get("incidents", [])
    return {
        "window_start": pd.Timestamp(start),
        "incidents": report,
        "tool_calls": len(tool_log),
        "seconds": round(time.time() - started),
        "cost_usd": round(cost, 3),
    }

first_run = await check_window("2019-03-11 00:00", "2019-03-11 06:00")
print(f"\n{len(first_run['incidents'])} incidents, {first_run['tool_calls']} tool calls, "
      f"{first_run['seconds']} seconds, ${first_run['cost_usd']}")
```

**Output (partial screenshot):**

<img src="images\img3-agent-first-window.png">

The agent started with one `screen_window` call. It then ran five queries at the same time, one for each of `machine-1-2`, `machine-1-5`, `machine-1-6`, `machine-1-7` and `machine-1-8`, to see the flagged metrics in 10-minute buckets next to the previous days. After that, it ran four minute-by-minute queries to find the exact start and end of the clearest spikes. It dismissed `machine-1-1` and `machine-1-7` and reported 5 incidents, with `10` tool calls in `158` seconds for `$0.226`.

The script below shows the reports from this first window as a table.

```python
first_report = pd.DataFrame(first_run["incidents"])
first_report[["server", "start", "end", "severity", "metrics", "summary"]]
```

**Output:**

<img src="images\img4-first-window-report.png">

The labels for this window are `machine-1-5` from 02:00 to 02:11 and `machine-1-6` from 03:23 to 03:27. The agent found both: it reported `machine-1-5` from 02:01 to 02:18 and `machine-1-6` from 03:22 to 03:24, one minute away from the labelled start in both cases. It also reported two bursts on `machine-1-2` and a rise of `m23` on `machine-1-8`, which the dataset does not label. For `machine-1-2`, the screen showed that `m07` had also crossed its limit on the previous day, so these bursts may be a regular job rather than a fault.


## Running the Agent Through Three Days

With one window working, we can let the agent go through all three days, from March 11 to March 14. This is 12 windows of 6 hours.

### Storing the Reports in GridDB

The `save_reports` function turns the incidents of one run into rows and inserts them into `agent_incidents` with the Web API. Each report gets its own `report_id`. We store the reports right after each window, so the agent can find the incidents it reported earlier when it checks the next window.

```python
next_report_id = 1

def save_reports(run):
    global next_report_id
    if not run["incidents"]:
        return
    rows = []
    for incident in run["incidents"]:
        rows.append({
            "report_id": next_report_id,
            "window_start": run["window_start"],
            "server": incident["server"],
            "start_ts": pd.Timestamp(incident["start"]),
            "end_ts": pd.Timestamp(incident["end"]),
            "severity": incident["severity"],
            "metrics": ",".join(incident["metrics"]),
            "summary": incident["summary"],
        })
        next_report_id += 1
    df = pd.DataFrame(rows)
    for col in ["window_start", "start_ts", "end_ts"]:
        df[col] = to_griddb_time(df[col])
    insert_rows("agent_incidents", df)

save_reports(first_run)
```

**Output:**

```
agent_incidents: inserted 5 / 5 rows
```

The loop below runs the remaining 11 windows. We turn off the step-by-step output and print one line per window instead.

```python
windows = pd.date_range(PERIOD_START, PERIOD_END, freq="6h")[:-1]
runs = [first_run]

for window_start in windows[1:]:
    run = await check_window(window_start, window_start + pd.Timedelta(hours=6), show_steps=False)
    save_reports(run)
    runs.append(run)
    print(f"{window_start:%b %d %H:%M}  incidents: {len(run['incidents'])}  tool calls: {run['tool_calls']:>2}  "
          f"time: {run['seconds']:>3}s  cost: ${run['cost_usd']:.2f}")

run_stats = pd.DataFrame([{k: v for k, v in r.items() if k != "incidents"} | {"incidents": len(r["incidents"])}
                          for r in runs])
print(f"\nTotal: {run_stats['incidents'].sum()} incidents, {run_stats['tool_calls'].sum()} tool calls, "
      f"{run_stats['seconds'].sum() / 60:.0f} minutes, ${run_stats['cost_usd'].sum():.2f}")
```

**Output:**

```
agent_incidents: inserted 2 / 2 rows
Mar 11 06:00  incidents: 2  tool calls: 13  time: 191s  cost: $0.28
agent_incidents: inserted 4 / 4 rows
Mar 11 12:00  incidents: 4  tool calls:  9  time: 170s  cost: $0.23
agent_incidents: inserted 2 / 2 rows
Mar 11 18:00  incidents: 2  tool calls:  8  time: 207s  cost: $0.26
agent_incidents: inserted 4 / 4 rows
Mar 12 00:00  incidents: 4  tool calls:  9  time: 169s  cost: $0.22
agent_incidents: inserted 5 / 5 rows
Mar 12 06:00  incidents: 5  tool calls:  9  time: 265s  cost: $0.49
agent_incidents: inserted 1 / 1 rows
Mar 12 12:00  incidents: 1  tool calls:  6  time: 121s  cost: $0.19
agent_incidents: inserted 9 / 9 rows
Mar 12 18:00  incidents: 9  tool calls:  9  time: 384s  cost: $0.48
agent_incidents: inserted 2 / 2 rows
Mar 13 00:00  incidents: 2  tool calls:  7  time:  96s  cost: $0.13
agent_incidents: inserted 4 / 4 rows
Mar 13 06:00  incidents: 4  tool calls:  6  time: 188s  cost: $0.24
agent_incidents: inserted 3 / 3 rows
Mar 13 12:00  incidents: 3  tool calls:  6  time: 141s  cost: $0.19
agent_incidents: inserted 5 / 5 rows
Mar 13 18:00  incidents: 5  tool calls: 10  time: 212s  cost: $0.32
Total: 46 incidents, 102 tool calls, 38 minutes, $3.26
```

Over the three days, the agent reported `46` incidents with `102` tool calls. All 12 windows together took `38` minutes and cost `$3.26`, or about `$0.27` per window. The busiest window was the evening of March 12 with `9` incidents, which also took the longest at `384` seconds.


## Checking the Agent Against the Labels

Now we can compare the agent's reports with the labelled incidents. Both are stored in GridDB, so we can do it with SQL.

### Matching Reports to Labels with SQL

A report matches a labelled incident when it is about the same server and the two time ranges overlap. The query below uses a `LEFT JOIN` from the labels to the reports with exactly this condition. A label without a matching report comes back with an empty `report_id`, which marks it as missed. From the same result, we count how many reports match at least one label.

```python
period = f"l.end_ts >= {ts_sql(PERIOD_START)} AND l.start_ts < {ts_sql(PERIOD_END)}"

matches = sql_df(f"""
    SELECT l.incident_id, l.server, l.start_ts, l.end_ts, l.minutes, l.metrics AS labelled_metrics,
           a.report_id, a.start_ts AS reported_start, a.end_ts AS reported_end, a.metrics AS reported_metrics
    FROM labelled_incidents l
    LEFT JOIN agent_incidents a
      ON a.server = l.server AND a.start_ts <= l.end_ts AND a.end_ts >= l.start_ts
    WHERE {period}
    ORDER BY l.start_ts
""")

found = matches.groupby("incident_id")["report_id"].apply(lambda s: s.notna().any())
total_reports = sql_df("SELECT COUNT(*) AS n FROM agent_incidents")["n"][0]
matched_reports = matches["report_id"].dropna().nunique()

print(f"Labelled incidents found: {found.sum()} of {len(found)} ({found.mean():.0%})")
print(f"Reports that match a labelled incident: {matched_reports} of {total_reports} ({matched_reports / total_reports:.0%})")
```

**Output:**

```
Labelled incidents found: 21 of 31 (68%)
Reports that match a labelled incident: 29 of 46 (63%)
```

The agent found `21` of the `31` labelled incidents, which is `68%`. Of its `46` reports, `29` (`63%`) overlap a labelled incident.

The next script splits the labelled incidents by length, and checks how many of the metrics in each matching report also appear in the label.

```python
labels_scored = in_period.set_index("incident_id").assign(found=found).reset_index()
labels_scored["length"] = pd.cut(labels_scored["minutes"], [0, 10, 60, 100000],
                                 labels=["up to 10 min", "11 to 60 min", "over 60 min"])
by_length = labels_scored.groupby("length", observed=True)["found"].agg(labelled="count", found="sum")
by_length["found_pct"] = (100 * by_length["found"] / by_length["labelled"]).round(0)
print(by_length.to_string())

# For the matched pairs, how many of the reported metrics are in the label?
pairs = matches.dropna(subset=["report_id"])
share = pairs.apply(lambda r: len(set(r["reported_metrics"].split(",")) & set(r["labelled_metrics"].split(",")))
                    / len(r["reported_metrics"].split(",")), axis=1)
print(f"\nReported metrics that also appear in the label: {share.mean():.0%} on average")
```

**Output:**

```
              labelled  found  found_pct
length                                  
up to 10 min        12      4       33.0
11 to 60 min         7      7      100.0
over 60 min         12     10       83.0
Reported metrics that also appear in the label: 75% on average
```

The agent found all `7` incidents between 11 and 60 minutes long and `10` of the `12` incidents longer than an hour. It found only `4` of the `12` incidents that last 10 minutes or less, which are mostly single spikes of 4 or 5 minutes. When a report matches a label, `75%` of the metrics it names also appear in the label on average.

### Looking at the Missed Incidents

The following script lists the labelled incidents that the agent did not report.

```python
missed = labels_scored[~labels_scored["found"]]
print(missed[["server", "start_ts", "end_ts", "minutes", "metrics"]].to_string(index=False))
```

**Output:**

```
     server            start_ts              end_ts  minutes                                                                     metrics
machine-1-6 2019-03-11 10:52:00 2019-03-11 10:55:00        4                                                             m09,m10,m11,m13
machine-1-2 2019-03-11 16:55:00 2019-03-11 16:58:00        4                                                                         m18
machine-1-8 2019-03-11 20:40:00 2019-03-11 22:36:00      117                                         m01,m02,m03,m04,m06,m07,m11,m14,m16
machine-1-6 2019-03-11 23:22:00 2019-03-11 23:25:00        4                                                             m09,m10,m11,m13
machine-1-7 2019-03-12 02:00:00 2019-03-12 02:03:00        4                                                                         m17
machine-1-6 2019-03-12 14:38:00 2019-03-12 14:41:00        4                                                             m09,m10,m11,m13
machine-1-8 2019-03-12 21:17:00 2019-03-12 21:21:00        5                                                             m06,m07,m11,m16
machine-1-8 2019-03-12 22:08:00 2019-03-12 22:12:00        5                                                                     m14,m15
machine-1-6 2019-03-13 10:51:00 2019-03-13 10:59:00        9 m01,m02,m03,m06,m09,m10,m11,m12,m13,m15,m19,m20,m21,m22,m23,m28,m30,m31,m32
machine-1-2 2019-03-13 22:45:00 2019-03-14 01:21:00      157                     m01,m06,m07,m11,m12,m14,m16,m19,m20,m21,m22,m23,m28,m31
```

Eight of the ten missed incidents last 10 minutes or less, such as the 4-minute rises of `m09`, `m10`, `m11` and `m13` on `machine-1-6`. The two long misses are `machine-1-8` on the evening of March 11 and `machine-1-2` from 22:45 on March 13. The second one starts in the last 75 minutes of the last window and continues past the end of our three days, so the agent saw only its beginning.

The query below does the opposite. It lists the reports that do not overlap any labelled incident. It uses a subquery with `NOT IN` to remove every report that has a match.

```python
false_alarms = sql_df(f"""
    SELECT a.report_id, a.server, a.start_ts, a.end_ts, a.severity, a.summary
    FROM agent_incidents a
    WHERE a.report_id NOT IN (
        SELECT a2.report_id FROM agent_incidents a2 JOIN labelled_incidents l
          ON a2.server = l.server AND a2.start_ts <= l.end_ts AND a2.end_ts >= l.start_ts)
    ORDER BY a.start_ts
""")
print(len(false_alarms), "reports without a label")
false_alarms.head()
```

**Output:**

<img src="images\img5-reports-without-label.png">

`17` reports do not overlap any label. `machine-1-2` has the most with `5`, followed by `machine-1-3` and `machine-1-5` with `3` each. The first report in the table is the `machine-1-2` burst from the first window, where seven metrics rose together for 63 minutes. The SMD labels may not cover every unusual period, so some of these reports may be real changes that the dataset does not mark, while others are normal patterns that the agent took for incidents.


## Visualizing the Results

We can also use Claude to draw charts of the results. The `generate_and_run_chart` function below sends Claude the result of a SQL query as a DataFrame, along with a description of the chart. Claude replies with matplotlib code. The function strips the markdown fences, runs the code and writes the chart to the `images` folder.

The function keeps the conversation in `chart_history`. The first request carries the rules for the code, and later requests only add the new data and the new description. Claude still sees the earlier charts, so it keeps the same style. The function uses a module-level `client` because it is not part of the agent.

```python
client = anthropic.Anthropic()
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
- Use a figure size around (12, 6) unless the request asks for another size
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

#### Chart 1: Labelled and Reported Incidents per Server

The first chart puts the labelled incidents and the agent's reports on one timeline, one row per server.

```python
# Chart 1: labelled incidents and agent reports on one timeline
os.makedirs("images", exist_ok=True)
timeline = sql_df(f"""
    SELECT 'labelled' AS source, server, start_ts, end_ts FROM labelled_incidents l WHERE {period}
    UNION ALL
    SELECT 'agent', server, start_ts, end_ts FROM agent_incidents
""")
generate_and_run_chart(timeline,
    "a timeline from 2019-03-11 to 2019-03-14 with one row per server (machine-1-1 at the top). "
    "Draw each labelled incident as a grey bar in the upper half of the row and each agent report as a "
    "blue bar in the lower half. Make bars at least 15 minutes wide so short incidents stay visible, and put "
    "the legend below the plot so it does not cover any bar.",
    save_path="images/img6-incident-timeline.png")
```

**Output:**

<img src="images\img6-incident-timeline.png">

The grey and blue bars line up for most of the long incidents, such as the ones on `machine-1-1` and `machine-1-3`. Several of the short grey marks on `machine-1-6` have no blue bar below them, which matches the low score for incidents of 10 minutes or less.

#### Chart 2: One Incident Up Close

The second chart zooms in on `machine-1-3` on the evening of March 12, where the labels show a long incident in `m12` and `m15`. The query averages four metrics in 5-minute buckets, and the chart shades the labelled period and the periods the agent reported.

```python
# Chart 2: five-minute averages of machine-1-3 around its evening incident
close_up = sql_df(f"""
    SELECT ts, AVG(m09) AS avg_m09, AVG(m12) AS avg_m12, AVG(m13) AS avg_m13, AVG(m15) AS avg_m15
    FROM server_1_3
    WHERE ts >= {ts_sql('2019-03-12 16:00')} AND ts < {ts_sql('2019-03-13 02:00')}
    GROUP BY RANGE(ts) EVERY(5, MINUTE)
""")
spans = sql_df(f"""
    SELECT 'labelled' AS source, start_ts, end_ts FROM labelled_incidents
    WHERE server = 'machine-1-3' AND end_ts >= {ts_sql('2019-03-12 16:00')} AND start_ts < {ts_sql('2019-03-13 02:00')}
    UNION ALL
    SELECT 'agent', start_ts, end_ts FROM agent_incidents
    WHERE server = 'machine-1-3' AND end_ts >= {ts_sql('2019-03-12 16:00')} AND start_ts < {ts_sql('2019-03-13 02:00')}
""")
print(spans.to_string(index=False))
generate_and_run_chart(close_up,
    "a line chart of avg_m09, avg_m12, avg_m13 and avg_m15 over time. Shade these periods: "
    + "; ".join(f"{r.source} {r.start_ts} to {r.end_ts}" for r in spans.itertuples())
    + ". Use light grey for labelled periods and light blue for agent periods, with a legend entry for each.",
    save_path="images/img7-incident-close-up.png")
```

**Output:**

<img src="images\img7-incident-close-up.png">

The labelled incident covers almost four hours, from 19:36 to 23:21, but the metrics only spike in short bursts inside it. The agent reported three separate incidents around the main groups of bursts, because its instructions treat a quiet gap of more than 30 minutes as the end of an incident. All three fall inside the labelled period.

#### Chart 3: Agent Work per Window

The last chart shows how much work the agent did in each window.

```python
# Chart 3: tool calls and cost of every 6-hour run
work = run_stats[["window_start", "incidents", "tool_calls", "cost_usd"]].copy()
work["window_start"] = work["window_start"].dt.strftime("%b %d %H:%M")
generate_and_run_chart(work,
    "a bar chart of tool_calls for each window_start with the number of incidents written on top of "
    "each bar, and the cost in dollars as a line on a second y-axis.",
    save_path="images/img8-agent-work-per-window.png")
```

**Output:**

<img src="images\img8-agent-work-per-window.png">

Most windows needed 6 to 13 tool calls. The cost does not follow the number of incidents closely: the two most expensive windows, March 12 at 06:00 and at 18:00, cost about `$0.49` and `$0.48`, while the window with the most tool calls, March 11 at 06:00, cost `$0.28`.


## Conclusion

In this article, we built a server monitoring agent with the Claude Agent SDK and GridDB Cloud. We stored minute-by-minute readings from 8 servers in GridDB time series containers and gave the agent two tools that query them over JDBC: a screening tool that compares every metric with the previous three days, and a SQL tool for follow-up questions. The agent checked three days of data in 6-hour windows and wrote structured incident reports, which we stored back in GridDB. The agent found `68%` of the labelled incidents and every incident between 11 and 60 minutes long, for `$3.26` over three days of data.

You could connect the same agent to live monitoring data and run it on a schedule, for example every hour. You could also give it a tool that sends its reports to a chat channel, or let it read the logs of a server when a metric looks wrong. For very short incidents, a lower threshold or 1-hour windows may help, at the cost of more tool calls.

You can get the notebook, the dataset files and the charts from my [GridDB Blogs repository on GitHub](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Building%20a%20Server%20Monitoring%20Agent%20with%20Claude%20and%20GridDB). For GridDB questions, ask on Stack Overflow and tag the post `griddb` so our engineers see it.
