An AI agent with a SQL tool can answer questions about a database on its own: it reads the question, writes a query, looks at the result and writes the answer. [Claude](https://platform.claude.com/docs/en/models/overview) is good at this, but SQL is not the same in every database. [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) has its own rules for timestamps, date functions, grouping and sorting, and a query in the style of PostgreSQL or MySQL often fails there. The agent then has to try again until a query works, which costs time and tokens. Some differences are worse, because the query runs and returns a wrong number without any error.

[Agent Skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) are a way to give Claude this kind of knowledge. A skill is a folder with a `SKILL.md` file, which holds instructions for one type of task. Claude first sees only the name and the description of a skill, and it loads the full instructions when a task needs them.

In this article, we will create a skill with the rules of GridDB SQL and measure what it changes. You will load a year of hourly weather data for ten US airports into GridDB Cloud and write a SQL agent on top of the [Claude Agent SDK](https://platform.claude.com/docs/en/agent-sdk/overview), which [Anthropic](https://www.anthropic.com/) publishes for Python. We then write the skill and ask the agent the same 20 questions twice, once without the skill and once with it. Every run and every SQL query of the agent goes into GridDB, and at the end we compare the two versions with SQL and three charts.


**Prerequisites**:
This article uses:

* A GridDB Cloud database. The [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo) offers GridDB Cloud with a free plan that you can use for this tutorial. Read the [Azure sign-up post](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) for the order itself and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) for the user account and the allowed IP addresses.
* An API key for Claude, which you create in the [Claude Console](https://platform.claude.com/). The Claude Agent SDK reads it from the `ANTHROPIC_API_KEY` variable.
* Java with the GridDB JDBC driver files, which the GridDB Cloud dashboard provides for download. The agent's SQL queries go through this driver.

The Web API puts the weather data into GridDB, and everything we read afterwards comes through JDBC.

Note: The notebook for this article is on GitHub in my [GridDB articles repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Creating%20a%20Claude%20Agent%20Skill%20for%20GridDB%20SQL%20Queries).


## Installing and Importing Required Libraries

The commands below install four libraries. `claude-agent-sdk` contains the Claude Agent SDK and brings its own Claude Code runtime, so you do not need Node.js. With `JPype1` and `jaydebeapi`, Python can use the JDBC driver of GridDB, and `python-dotenv` loads the `.env` file.

```
!pip install -q python-dotenv
!pip install -q claude-agent-sdk
!pip install -q JPype1
!pip install -q jaydebeapi
```

Then we import the modules. From the Agent SDK we need `query`, which runs the agent, the `tool` decorator and `create_sdk_mcp_server` for our SQL tool, `ClaudeAgentOptions` for the settings of the agent, and three message types that we read while the agent works.

```python
import os
import re
import glob
import json
import time
import base64
import shutil
import tempfile
import urllib.parse

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jpype
import jaydebeapi
from claude_agent_sdk import (query, tool, create_sdk_mcp_server, ClaudeAgentOptions,
                              AssistantMessage, ToolUseBlock, ResultMessage)

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Downloading the Hourly Weather Data

The [Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) (ISD) holds the weather observations of thousands of stations worldwide, and the United States [National Oceanic and Atmospheric Administration](https://www.noaa.gov/) (NOAA) maintains it. Its ISD-Lite version keeps eight values per hour in a simple text format, and NOAA publishes the files in its [open data bucket on AWS](https://registry.opendata.aws/noaa-isd/). We take the year 2024 for the weather stations of ten large US airports. The script reads one compressed file per airport and gives every row the airport code.

```python
# NOAA station IDs (USAF-WBAN) of the ten airports and the codes we use for them
AIRPORTS = {
    "744860-94789": "JFK",  # New York, John F. Kennedy
    "722950-23174": "LAX",  # Los Angeles
    "725300-94846": "ORD",  # Chicago O'Hare
    "722190-13874": "ATL",  # Atlanta
    "722590-03927": "DFW",  # Dallas/Fort Worth
    "725650-03017": "DEN",  # Denver
    "727930-24233": "SEA",  # Seattle-Tacoma
    "722020-12839": "MIA",  # Miami
    "722780-23183": "PHX",  # Phoenix
    "725090-14739": "BOS",  # Boston Logan
}
ISD_LITE_COLUMNS = ["year", "month", "day", "hour", "temp", "dew_point", "pressure", "wind_dir",
                    "wind_speed", "sky_cover", "precip_1h", "precip_6h"]

frames = []
for station_id, code in AIRPORTS.items():
    url = f"https://noaa-isd-pds.s3.amazonaws.com/isd-lite/data/2024/{station_id}-2024.gz"
    frame = pd.read_csv(url, sep=r"\s+", header=None, names=ISD_LITE_COLUMNS, na_values=[-9999])
    frame.insert(0, "station", code)
    frames.append(frame)

raw = pd.concat(frames, ignore_index=True)
print(raw.shape)
raw.head()
```

**Output:**

```
(87692, 13)
```

The ten files hold `87,692` hourly rows. In ISD-Lite, temperatures, dew points, pressures, wind speeds and rain amounts are stored as whole numbers multiplied by ten, so `94` means 9.4 °C, and `-9999` marks a missing value. The next script divides these columns by ten, combines the date and the hour into one timestamp, and keeps the columns we need. `sky_cover` and `precip_6h` are missing for most hours, so we leave them out.

```python
weather = pd.DataFrame({
    "station": raw["station"],
    "obs_time": pd.to_datetime(raw[["year", "month", "day", "hour"]]),
    "temp_c": raw["temp"] / 10,
    "dew_point_c": raw["dew_point"] / 10,
    "pressure_hpa": raw["pressure"] / 10,
    "wind_dir_deg": raw["wind_dir"].astype("float64"),
    "wind_speed_ms": raw["wind_speed"] / 10,
    # -1 means a trace of rain that was too small to measure, so we count it as 0 mm.
    "precip_1h_mm": raw["precip_1h"].where(raw["precip_1h"] != -1, 0) / 10,
})

print(weather.shape)
print("Share of missing values:")
print(weather.isna().mean().round(3).to_string())
weather.head()
```

**Output:**

<img src="images\img1-airport-weather.png">

We have `87,692` rows with eight columns. The times are in UTC. Almost every hour has a temperature, while wind direction is missing in `3.1%` of the hours and the hourly rain in `5.1%`. These gaps become `NULL` values in GridDB, and some of our questions depend on how a query treats them.


## Storing the Weather Data in GridDB

The Web API calls in this section create the containers and load the weather rows.

### Creating a GridDB Connection

This script builds the `headers` for the Web API from the address, the username and the password in the `.env` file, and calls `checkConnection` to see whether GridDB accepts them.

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

The status code `200` confirms that the connection works.

### Creating the Containers

We create three collection containers. `airport_weather` gets the columns of the `weather` DataFrame, with GridDB types from the `type_mapping` dictionary. `skill_test_runs` will hold one row per question and agent run, with the result and the cost, and `agent_queries` will hold every SQL query the agent sends, with the type of error if the query failed.

```python
# Mapping pandas dtypes to GridDB types
type_mapping = {
    "int64": "LONG",
    "float64": "DOUBLE",
    "bool": "BOOL",
    "datetime64[ns]": "TIMESTAMP",
    "object": "STRING",
}

containers = {
    # The weather data: one row per airport and hour
    "airport_weather": [{"name": col, "type": type_mapping[str(dtype)]} for col, dtype in weather.dtypes.items()],
    # One row per question and agent run
    "skill_test_runs": [
        {"name": "question_id", "type": "LONG"},
        {"name": "with_skill", "type": "BOOL"},
        {"name": "correct", "type": "BOOL"},
        {"name": "sql_queries", "type": "LONG"},
        {"name": "sql_errors", "type": "LONG"},
        {"name": "skill_loaded", "type": "BOOL"},
        {"name": "cost_usd", "type": "DOUBLE"},
        {"name": "seconds", "type": "DOUBLE"},
        {"name": "answer_number", "type": "DOUBLE"},
        {"name": "answer_text", "type": "STRING"},
    ],
    # One row for every SQL query the agent sent
    "agent_queries": [
        {"name": "question_id", "type": "LONG"},
        {"name": "with_skill", "type": "BOOL"},
        {"name": "attempt", "type": "LONG"},
        {"name": "sql_text", "type": "STRING"},
        {"name": "error_type", "type": "STRING"},
    ],
}

url = f"{base_url}/containers"
for name, columns in containers.items():
    payload = json.dumps({
        "container_name": name,
        "container_type": "COLLECTION",
        "rowkey": False,
        "columns": columns
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{name} - Status Code: {response.status_code}")
print("airport_weather columns:", [f"{c['name']}:{c['type']}" for c in containers["airport_weather"]])
```

**Output:**

```
airport_weather - Status Code: 201
skill_test_runs - Status Code: 201
agent_queries - Status Code: 201
airport_weather columns: ['station:STRING', 'obs_time:TIMESTAMP', 'temp_c:DOUBLE', 'dew_point_c:DOUBLE', 'pressure_hpa:DOUBLE', 'wind_dir_deg:DOUBLE', 'wind_speed_ms:DOUBLE', 'precip_1h_mm:DOUBLE']
```

The three `201` codes show that GridDB created all three containers. `obs_time` is a `TIMESTAMP` column, which is important for the date and time functions of GridDB SQL.

### Inserting the Weather Data

The functions in the next script are the ones we use for all uploads in this article. `to_griddb_time` writes timestamps in the ISO 8601 format with a `Z` at the end, `format_row` turns missing values into `None` and booleans into the text `true` or `false`, and `insert_rows` uploads the rows in groups of 10,000.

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

upload = weather.copy()
upload["obs_time"] = to_griddb_time(upload["obs_time"])
insert_rows("airport_weather", upload)
```

**Output:**

```
airport_weather: inserted 87692 / 87692 rows
```

GridDB received all `87,692` rows.


## Querying the Data with SQL over JDBC

From now on, all queries, including the queries of the agent, go to GridDB over JDBC.

### Opening the JDBC Connection

For JDBC, the GridDB Cloud dashboard gives you three things. The library bundle on the Support page contains a `JDBC` folder, and its jar files go into a `jars` folder in the same place as the notebook. The Overview page of the cluster lists a notification provider URL, which you save in `.env` as `azure_provider_url`. Finally, the GRIDDB ACCESS tab keeps a separate list of allowed IP addresses, which is not the same as the list for the Web API. The [GridDB post on connecting from your own machine](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) covers these settings with screenshots.

The script starts the Java virtual machine with the jars, connects through `jaydebeapi` and defines `sql_df`, our helper that hands back each query result as a DataFrame. A first query counts the hours and summarizes the temperatures of each airport.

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

overview = sql_df("""
    SELECT station, COUNT(*) AS hours, ROUND(AVG(temp_c), 1) AS avg_temp_c,
           MIN(temp_c) AS min_temp_c, MAX(temp_c) AS max_temp_c
    FROM airport_weather
    GROUP BY station
    ORDER BY avg_temp_c DESC
""")
print(overview.to_string(index=False))
```

**Output:**

```
station  hours  avg_temp_c  min_temp_c  max_temp_c
    PHX   8770        25.8         2.2        47.2
    MIA   8767        25.6        11.1        36.7
    DFW   8777        20.8       -11.7        41.1
    ATL   8780        18.7       -10.0        37.2
    LAX   8769        16.5         5.6        38.3
    JFK   8764        13.8       -10.6        34.4
    ORD   8766        12.8       -23.3        37.2
    DEN   8775        12.1       -26.7        38.3
    BOS   8777        11.9       -12.2        36.7
    SEA   8747        11.7        -9.4        36.1
```

Each airport has between `8,747` and `8,780` hours, close to the 8,784 hours of the leap year 2024. Phoenix is the warmest airport, with an average of `25.8` °C and a highest reading of `47.2` °C, while the coldest hour of the year was `-26.7` °C in Denver.

### Seeing Where GridDB SQL Differs

Before we build the agent, let us look at the problem it will run into. The script sends five queries in the usual style of other databases and one query written the GridDB way. `short_error` keeps only the error code and the reason from the long JDBC error message.

```python
def short_error(error):
    # Keep the GridDB error code and reason, without the repeated SQL text.
    message = str(error).split("\n")[0]
    message = message[message.find("["):] if "[" in message else message
    return message.split(" on preparing statement")[0]

attempts = {
    "Date as a plain string": "SELECT COUNT(*) FROM airport_weather WHERE obs_time >= '2024-07-01'",
    "EXTRACT with FROM": "SELECT EXTRACT(MONTH FROM obs_time) AS month FROM airport_weather LIMIT 1",
    "DATE_TRUNC function": "SELECT DATE_TRUNC('day', obs_time) AS day FROM airport_weather LIMIT 1",
    "GROUP BY an expression": "SELECT EXTRACT(MONTH, obs_time) AS month, COUNT(*) AS n FROM airport_weather GROUP BY EXTRACT(MONTH, obs_time)",
    "WITH clause": "WITH t AS (SELECT station FROM airport_weather) SELECT COUNT(*) AS n FROM t",
    "GridDB form": "SELECT EXTRACT(MONTH, obs_time) AS month, COUNT(*) AS n FROM airport_weather "
                   "WHERE obs_time >= TIMESTAMP('2024-07-01') GROUP BY month ORDER BY month",
}
for name, sql in attempts.items():
    try:
        result = sql_df(sql)
        print(f"{name}: works, {len(result)} rows")
    except Exception as e:
        print(f"{name}: {short_error(e)}")
```

**Output:**

```
Date as a plain string: [305010:SQL_PROC_UNSUPPORTED_TYPE_CONVERSION] Illegal type conversion
EXTRACT with FROM: [240001:SQL_COMPILE_SYNTAX_ERROR] Parse SQL failed, reason = Syntax error at or near "FROM" (line=1, column=21)
DATE_TRUNC function: [240010:SQL_COMPILE_FUNCTION_NOT_FOUND] Unknown function (name=DATE_TRUNC)
GROUP BY an expression: [240001:SQL_COMPILE_SYNTAX_ERROR] Grouping key must be column or column reference
WITH clause: [240001:SQL_COMPILE_SYNTAX_ERROR] Parse SQL failed, reason = Syntax error at or near "WITH" (line=1, column=0)
GridDB form: works, 6 rows
```

All five queries in the usual style fail, and each one fails for a different reason. GridDB does not compare a timestamp with a plain string, it writes `EXTRACT` with a comma instead of `FROM`, it has no `DATE_TRUNC`, it groups only by columns and aliases, and it does not know `WITH`. The query written the GridDB way returns its `6` rows.

The failed queries are the easy case, because the error message says what is wrong. The next script shows two queries that run without any error and still give a wrong result.

```python
print("Share of hours at 40 °C or more in Phoenix, divided as integers:")
print(sql_df("""
    SELECT SUM(CASE WHEN temp_c >= 40 THEN 1 ELSE 0 END) * 100 / COUNT(*) AS pct
    FROM airport_weather WHERE station = 'PHX'
""").to_string(index=False))
print()
print("The same share with 100.0:")
print(sql_df("""
    SELECT SUM(CASE WHEN temp_c >= 40 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct
    FROM airport_weather WHERE station = 'PHX'
""").to_string(index=False))
print()
print("The windiest hours in Denver, sorted with ORDER BY ... DESC:")
print(sql_df("""
    SELECT obs_time, wind_speed_ms FROM airport_weather
    WHERE station = 'DEN' ORDER BY wind_speed_ms DESC LIMIT 3
""").to_string(index=False))
```

**Output:**

```
Share of hours at 40 °C or more in Phoenix, divided as integers:
 pct
  10

The same share with 100.0:
      pct
10.239453

The windiest hours in Denver, sorted with ORDER BY ... DESC:
           obs_time wind_speed_ms
2024-09-06 20:00:00          None
2024-08-27 18:00:00          None
2024-06-21 19:00:00          None
```

Dividing two integers in GridDB gives an integer, so the share of hours at 40 °C or more in Phoenix comes out as `10` instead of `10.24` percent. In the second query, `ORDER BY ... DESC` puts the hours without a wind reading at the top, because GridDB treats `NULL` as the largest value. Neither query shows an error, so an agent could report these numbers without noticing anything.


## Building the SQL Agent

The agent gets one tool for SQL and a system prompt that describes the data. Both stay the same in all runs, with and without the skill, so the skill is the only difference between the two versions.

### Creating the SQL Tool

Custom tools of the Claude Agent SDK live in an MCP server that runs inside our own Python process. With the `@tool` decorator, the async function `run_sql` becomes a tool that has a name, a description and a single input for the query. `create_sdk_mcp_server` then puts the tool into a server that we hand to the agent.

`run_sql` only accepts queries that start with `SELECT` or `WITH`, so the agent cannot change the data. It runs the query with `sql_df` and returns at most 100 rows as CSV text. If GridDB rejects the query, the tool returns the error message to the agent, so the agent can fix its query. Every query also goes into `query_log` together with the type of error, which is the GridDB reason without details such as the column position, so that the same mistake always gets the same name.

```python
query_log = []

@tool("run_sql",
      "Run one read-only SQL query on the GridDB database. Returns at most 100 rows as CSV.",
      {"query": str})
async def run_sql(args):
    sql = args["query"].strip().rstrip(";")
    entry = {"sql_text": sql, "error_type": None}
    query_log.append(entry)
    if not sql.lower().startswith(("select", "with")):
        entry["error_type"] = "Only SELECT queries are allowed"
        return {"content": [{"type": "text", "text": entry["error_type"]}], "is_error": True}
    try:
        result = sql_df(sql)
    except Exception as e:
        error = short_error(e)
        # Remove the details in brackets so that the same kind of error gets the same name.
        entry["error_type"] = re.sub(r"\s*\((name|line|reason)[^)]*\)", "", error.split("] ", 1)[-1]).strip()
        return {"content": [{"type": "text", "text": f"SQL error: {error}"}], "is_error": True}
    return {"content": [{"type": "text", "text": result.head(100).to_csv(index=False)}]}

griddb_tools = create_sdk_mcp_server(name="griddb", tools=[run_sql])
print("Tool ready:", run_sql.name)
```

**Output:**

```
Tool ready: run_sql
```

The tool is ready, and the agent will see it as `mcp__griddb__run_sql`.

### Writing the Agent Instructions

The system prompt names the container and its columns and says that times are stored in UTC. It also lists the UTC offset of every airport, because several questions ask about local days or hours. The prompt says nothing about the rules of GridDB SQL, because these rules will be in the skill.

Each question says which number goes into `answer_number` and which name or time goes into `answer_text`. `ANSWER_SCHEMA` makes the agent end every run with a JSON object with these two fields, which lets us check the answers with code.

```python
SYSTEM_PROMPT = """You answer questions about hourly weather observations stored in a GridDB database.
Use the run_sql tool to query the data.

The container airport_weather has one row per airport and hour of 2024 with these columns:
station (STRING: JFK, LAX, ORD, ATL, DFW, DEN, SEA, MIA, PHX, BOS), obs_time (TIMESTAMP, UTC), temp_c,
dew_point_c, pressure_hpa (sea-level pressure), wind_dir_deg, wind_speed_ms and precip_1h_mm (rain in
the past hour). Missing readings are NULL.

Local time at the airports in 2024 (daylight saving time ran from March 10 to November 3):
JFK, BOS, ATL, MIA: UTC-5, or UTC-4 during daylight saving time. ORD, DFW: UTC-6, or UTC-5.
DEN: UTC-7, or UTC-6. PHX: UTC-7 all year. LAX, SEA: UTC-8, or UTC-7.

Answer with numbers from the database. Each question says what to put in answer_number and answer_text.
Write dates and times as YYYY-MM-DD HH:MM."""

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer_number", "answer_text"],
    "properties": {
        "answer_number": {"type": ["number", "null"]},
        "answer_text": {"type": "string"},
    },
}
```


## Creating the GridDB SQL Skill

A skill starts with a short header between two `---` lines. `name` is the name of the skill, and `description` tells Claude what the skill covers and when to use it. Claude reads only these two lines at the start of a run, and it loads the rest of the file when it decides that the task needs it. Our description says to use the skill before writing or fixing any SQL query for GridDB.

The body lists the rules we found by testing GridDB Cloud with many queries, grouped into time values, grouping and sorting, and other rules. Each rule says what fails and what to write instead, often with a short example. The last part asks Claude to check its result before it answers. The script stores the text in `SKILL_MD`.

```python
SKILL_MD = """---
name: griddb-sql
description: Rules for writing SQL that runs on GridDB, covering timestamps, date functions, time zones, GROUP BY, ORDER BY, NULL sorting and division. Use this skill before you write or fix any SQL query for a GridDB database.
---

# Writing SQL for GridDB

GridDB SQL is not PostgreSQL or MySQL. Queries written the usual way often fail or, worse, return wrong numbers without an error. Follow these rules.

## Time values
- Compare a TIMESTAMP column only with TIMESTAMP('2024-07-01T00:00:00Z') or TIMESTAMP('2024-07-01'). A plain string such as '2024-07-01' fails with "Illegal type conversion". TIMESTAMP '2024-07-01 00:00:00' and a space between date and time are syntax errors.
- Stored timestamps are in UTC.
- Parts of a time: EXTRACT(YEAR, ts), EXTRACT(MONTH, ts), EXTRACT(DAY, ts), EXTRACT(HOUR, ts), EXTRACT(DAY_OF_WEEK, ts), EXTRACT(DAY_OF_YEAR, ts). Use a comma, not FROM. DAY_OF_WEEK returns 0 for Sunday, 1 for Monday, up to 6 for Saturday.
- Whole days: STRFTIME('%Y-%m-%d', ts) or TIMESTAMP_TRUNC(DAY, ts). DATE(), DATE_TRUNC, TO_CHAR and CAST(ts AS DATE) do not exist.
- Time arithmetic: TIMESTAMP_ADD(HOUR, ts, -6) and TIMESTAMP_DIFF(DAY, later_ts, earlier_ts). INTERVAL does not exist.
- Local time: EXTRACT, STRFTIME and TIMESTAMP_TRUNC take an optional UTC offset as the last argument, for example EXTRACT(HOUR, ts, '-06:00'). Zone names such as 'America/Denver' fail, so use the offset that applies on those dates (daylight saving time changes it).

## Grouping and sorting
- GROUP BY cannot take an expression. Give the expression an alias in SELECT and group by the alias:
  SELECT EXTRACT(MONTH, ts) AS month, AVG(x) AS avg_x FROM t GROUP BY month
- HAVING cannot use an alias. Repeat the aggregate: HAVING AVG(x) > 20.
- ORDER BY can only use columns and aliases from the SELECT list. To sort by an aggregate, select it with an alias and order by the alias.
- NULL counts as the largest value: it comes first with ORDER BY ... DESC and last with ASC. When you look for the highest value, add WHERE col IS NOT NULL. MAX, MIN, AVG and SUM already skip NULL.
- Time buckets: GROUP BY RANGE(ts) EVERY(1, DAY) needs a WHERE clause that limits ts to a time range, cannot be combined with other grouping columns, and its aliases must not have the same name as a column (AVG(x) AS x fails with "Multiple column matched").

## Other rules
- These functions do not exist: DATE, DATE_TRUNC, TO_CHAR, MONTH, YEAR, DAYOFWEEK, MOD, SUBSTRING, CONCAT. Use EXTRACT, STRFTIME, the % operator, SUBSTR and the || operator instead.
- A subquery in FROM must have an alias: FROM (SELECT ...) t.
- Dividing two integers returns an integer (38 instead of 38.97). Write 100.0 * COUNT(...) / COUNT(*) or CAST(x AS DOUBLE).
- There is no WITH clause. Put the inner query in FROM instead.
- There is no TOP, NULLS FIRST, NULLS LAST or ILIKE. Use LIMIT, and LOWER(col) LIKE 'abc%'.
- These work: MEDIAN(x), PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x), window functions such as ROW_NUMBER() and LAG(), joins, UNION ALL, CASE, COALESCE, ROUND, CAST.

## Before you answer
Check the result: a maximum must not be NULL, a percentage must be between 0 and 100, day names must follow the DAY_OF_WEEK numbering above, and the number of rows must be what you expected.
"""

print(len(SKILL_MD.split()), "words in SKILL.md")
```

**Output:**

```
543 words in SKILL.md
```

The skill has `543` words, which is short enough for Claude to read in full whenever it writes a query.

### Running the Agent with and without the Skill

The Agent SDK finds skills in the `.claude/skills` folder of the agent's working folder. `ask_agent` creates a new, empty temporary folder for every run and uses it as the working folder (`cwd`), so no settings of other projects on your computer can reach the agent. With `use_skill=True`, it writes `SKILL.md` into `.claude/skills/griddb-sql/` inside that folder and sets three options, as the [Agent SDK skills guide](https://platform.claude.com/docs/en/agent-sdk/skills) describes:

* `skills=["griddb-sql"]` turns on our skill and only our skill.
* `tools=["Skill"]` gives the agent the built-in `Skill` tool, which loads the instructions of a skill. Without this tool, the agent cannot read the skill.
* `setting_sources=["project"]` lets the SDK read the `.claude` folder of the working folder.

Without the skill, `tools=[]` turns off all built-in tools and `setting_sources=[]` stops the SDK from reading any settings. The other options are the same in both versions. The agent runs on Claude Sonnet 5.5 with `effort="medium"`, and `max_turns` and `max_budget_usd` end any run that takes too many steps or costs too much. You can test another Claude model by changing `model`.

While the agent works, `query` returns its messages one by one. We watch the assistant messages for a call of the `Skill` tool, which tells us whether the agent loaded the skill, and read the answer and the cost of the run from the `ResultMessage` at the end.

```python
async def ask_agent(question, use_skill):
    query_log.clear()
    # An empty folder as the working directory, so no other project settings reach the agent
    workspace = tempfile.mkdtemp(prefix="griddb_agent_")
    if use_skill:
        skill_folder = os.path.join(workspace, ".claude", "skills", "griddb-sql")
        os.makedirs(skill_folder)
        with open(os.path.join(skill_folder, "SKILL.md"), "w") as f:
            f.write(SKILL_MD)
        skill_options = {"tools": ["Skill"], "skills": ["griddb-sql"], "setting_sources": ["project"]}
    else:
        skill_options = {"tools": [], "setting_sources": []}

    options = ClaudeAgentOptions(
        model="claude-sonnet-5-5",
        effort="medium",
        system_prompt=SYSTEM_PROMPT,
        cwd=workspace,
        mcp_servers={"griddb": griddb_tools},
        allowed_tools=["mcp__griddb__run_sql"],
        output_format={"type": "json_schema", "schema": ANSWER_SCHEMA},
        max_turns=40,
        max_budget_usd=1.0,
        **skill_options,
    )

    started = time.time()
    skill_loaded, result = False, None
    async for message in query(prompt=question, options=options):
        if isinstance(message, AssistantMessage):
            skill_loaded |= any(isinstance(b, ToolUseBlock) and b.name == "Skill" for b in message.content)
        elif isinstance(message, ResultMessage):
            result = message
    shutil.rmtree(workspace, ignore_errors=True)

    return {
        "answer": result.structured_output or {},
        "queries": list(query_log),
        "skill_loaded": skill_loaded,
        "cost_usd": result.total_cost_usd,
        "seconds": round(time.time() - started, 1),
    }
```

### Testing One Question

We start with one question in both versions. It asks for the day of the week with the most rain hours in Denver.

```python
question = ("At DEN, on which day of the week did it rain most often in 2024? Count the hours with "
            "precip_1h_mm above 0 and use UTC dates. Put the day name in answer_text and the number of "
            "rain hours in answer_number.")

for use_skill in (False, True):
    result = await ask_agent(question, use_skill)
    print(f"With skill: {use_skill} | skill loaded: {result['skill_loaded']} | "
          f"cost: ${result['cost_usd']:.3f} | {result['seconds']} seconds")
    for i, entry in enumerate(result["queries"], 1):
        status = f"ERROR {entry['error_type']}" if entry["error_type"] else "OK"
        print(f"  query {i}: {status}")
        print(f"    {' '.join(entry['sql_text'].split())[:150]}")
    print("  answer:", result["answer"])
    print()
```

**Output (partial screenshot):**

<img src="images\img2-one-question-test.png">

Both versions found the right answer: `87` rain hours, more than on any other day, fell on a Saturday. Without the skill, the agent first tried `DAYOFWEEK`, which GridDB does not have, then switched to `STRFTIME('%w', ...)` and ran a third query to check which number stands for which day. With the skill, it loaded the skill and needed a single `EXTRACT(DAY_OF_WEEK, ...)` query, which took `6.2` seconds instead of `8.8`. This time the run with the skill cost a little more, `$0.014` against `$0.012`, because reading the skill adds tokens. The script prints only the first 150 characters of each query.


## Testing the Skill on 20 Questions

One question is not enough to judge the skill, so we prepare 20 questions with known answers.

### Writing the Questions and the Correct Answers

The questions are the kind of things you could ask about weather data: averages for a month, the highest values and when they happened, counts of days, percentages, local hours, and comparisons between airports. Several of them need the GridDB features we looked at above, such as date functions, grouping by a computed value, `NULL` values and division.

We work out every correct answer with pandas from the `weather` DataFrame, without SQL, so the answer key does not depend on GridDB at all. `add` stores each question with its correct number, the words that must appear in `answer_text`, such as an airport code or a date, and the allowed difference for the number. For values rounded to one decimal, we allow `0.05`, and counts must match exactly.

```python
w = weather
def at(code):
    return w[w["station"] == code]

def between(df, start, end):
    return df[(df["obs_time"] >= start) & (df["obs_time"] < end)]

def local_hour(df, offset_hours):
    return (df["obs_time"] + pd.Timedelta(hours=offset_hours)).dt.hour

questions = []
def add(question, number, words=(), tolerance=0.05):
    questions.append({"id": len(questions) + 1, "question": question,
                      "number": float(number), "words": list(words), "tolerance": tolerance})

add("What was the average temperature at JFK in July 2024 (UTC dates)? Put the temperature in °C, rounded to one decimal, in answer_number.",
    round(between(at("JFK"), "2024-07-01", "2024-08-01")["temp_c"].mean(), 1))

den = at("DEN")
add("What was the highest wind speed measured at Denver (DEN) in 2024, and when was it first measured? Put the speed in m/s in answer_number and the UTC time in answer_text.",
    den["wind_speed_ms"].max(), [den.loc[den["wind_speed_ms"].idxmax(), "obs_time"].strftime("%Y-%m-%d %H:%M")])

phx = at("PHX")
add("What percentage of all hourly readings at Phoenix (PHX) in 2024 had a temperature of 40 °C or more? Put the percentage, rounded to two decimals, in answer_number.",
    round(100 * (phx["temp_c"] >= 40).sum() / len(phx), 2), tolerance=0.01)

rain_days = den[den["precip_1h_mm"] > 0]["obs_time"].dt.day_name().value_counts()
add("At DEN, on which day of the week did it rain most often in 2024? Count the hours with precip_1h_mm above 0 and use UTC dates. Put the day name in answer_text and the number of rain hours in answer_number.",
    rain_days.iloc[0], [rain_days.index[0]], tolerance=0)

july = between(den, "2024-07-01T06:00", "2024-08-01T06:00")
add("In July 2024, at which local hour of the day (0 to 23) was Denver (DEN) warmest on average? Put the hour in answer_number.",
    july.groupby(local_hour(july, -6))["temp_c"].mean().idxmax(), tolerance=0)

phx_local_day = (phx["obs_time"] - pd.Timedelta(hours=7)).dt.date
add("On how many local days in 2024 did Phoenix (PHX) reach 45 °C or more? Put the number of days in answer_number.",
    (phx.groupby(phx_local_day)["temp_c"].max() >= 45).sum(), tolerance=0)

mia = at("MIA")
mia_months = mia.groupby(mia["obs_time"].dt.month)["precip_1h_mm"].sum()
add("Which month of 2024 (UTC) had the most rain at Miami (MIA)? Put the month name in answer_text and the rain total in mm, rounded to one decimal, in answer_number.",
    round(mia_months.max(), 1), [pd.Timestamp(2024, mia_months.idxmax(), 1).month_name()])

ranges = w.groupby("station")["temp_c"].agg(lambda t: t.max() - t.min())
add("Which airport had the largest difference between its highest and lowest temperature in 2024? Put the airport code in answer_text and the difference in °C in answer_number.",
    round(ranges.max(), 1), [ranges.idxmax()])

add("What was the median dew point at Miami (MIA) in August 2024 (UTC dates)? Put it in °C in answer_number.",
    between(mia, "2024-08-01", "2024-09-01")["dew_point_c"].median())

den_sorted = den.sort_values("obs_time")
add("What was the largest temperature drop at Denver (DEN) between two consecutive hourly readings in 2024? Put the drop in °C, as a positive number, in answer_number.",
    round((den_sorted["temp_c"].shift(1) - den_sorted["temp_c"]).max(), 1))

no_direction = w[w["wind_dir_deg"].isna()]["station"].value_counts()
add("Which airport has the most hourly readings without a wind direction (wind_dir_deg is NULL) in 2024? Put the airport code in answer_text and the number of readings in answer_number.",
    no_direction.iloc[0], [no_direction.index[0]], tolerance=0)

sea_rain = at("SEA")[at("SEA")["precip_1h_mm"] > 0]
cold_months = sea_rain["obs_time"].dt.month.isin([1, 2, 3, 10, 11, 12])
add("What share of the 2024 rain hours at Seattle (SEA), meaning hours with precip_1h_mm above 0, fell in January to March or October to December (UTC)? Put the percentage, rounded to one decimal, in answer_number.",
    round(100 * cold_months.mean(), 1))

ord_jan = between(at("ORD"), "2024-01-01", "2024-02-01")
add("How many UTC days in January 2024 had an average temperature below 0 °C at Chicago O'Hare (ORD)? Put the number of days in answer_number.",
    (ord_jan.groupby(ord_jan["obs_time"].dt.date)["temp_c"].mean() < 0).sum(), tolerance=0)

maxima = w.groupby("station")["temp_c"].max()
add("Each airport has a hottest temperature for 2024. Which airport's hottest temperature was the lowest? Put the airport code in answer_text and that temperature in °C in answer_number.",
    maxima.min(), [maxima.idxmin()])

jfk = at("JFK")
weekend = jfk["obs_time"].dt.dayofweek >= 5
add("At JFK in 2024, what was the average temperature on weekends (Saturday and Sunday, UTC dates) minus the average temperature on weekdays? Put the difference in °C, rounded to two decimals, in answer_number.",
    round(jfk[weekend]["temp_c"].mean() - jfk[~weekend]["temp_c"].mean(), 2), tolerance=0.01)

atl = at("ATL")
atl_days = atl.groupby(atl["obs_time"].dt.date)["temp_c"].mean()
add("Using UTC days, what was the highest daily average temperature at Atlanta (ATL) in 2024, and on which date? Put the temperature in °C, rounded to one decimal, in answer_number and the date in answer_text.",
    round(atl_days.max(), 1), [str(atl_days.idxmax())])

pairs = at("BOS").merge(mia, on="obs_time", suffixes=("_bos", "_mia"))
add("In 2024, in how many hours was it warmer at Boston (BOS) than at Miami (MIA) at the same time? Put the number of hours in answer_number.",
    (pairs["temp_c_bos"] > pairs["temp_c_mia"]).sum(), tolerance=0)

lowest = w.loc[w["pressure_hpa"].idxmin()]
add("What was the lowest sea-level pressure at any of the ten airports in 2024? Put the pressure in hPa in answer_number and the airport code and UTC time in answer_text.",
    lowest["pressure_hpa"], [lowest["station"], lowest["obs_time"].strftime("%Y-%m-%d %H:%M")])

wettest = w.loc[w["precip_1h_mm"].idxmax()]
add("What was the most rain that fell in a single hour at any airport in 2024? Put the amount in mm in answer_number and the airport code in answer_text.",
    wettest["precip_1h_mm"], [wettest["station"]])

lax_aug = between(at("LAX"), "2024-08-01T07:00", "2024-09-01T07:00")
afternoon = local_hour(lax_aug, -7).between(12, 17)
add("In August 2024, what was the average wind speed at LAX between 12:00 and 17:59 local time? Put the speed in m/s, rounded to two decimals, in answer_number.",
    round(lax_aug[afternoon]["wind_speed_ms"].mean(), 2), tolerance=0.01)

answer_key = pd.DataFrame(questions)[["id", "number", "words", "tolerance"]]
print(answer_key.to_string(index=False))
```

**Output:**

```
 id  number                   words  tolerance
  1   25.10                      []       0.05
  2   17.00      [2024-05-07 22:00]       0.05
  3   10.24                      []       0.01
  4   87.00              [Saturday]       0.00
  5   15.00                      []       0.00
  6   17.00                      []       0.00
  7  406.00                  [June]       0.05
  8   65.00                   [DEN]       0.05
  9   24.40                      []       0.05
 10   11.70                      []       0.05
 11  591.00                   [PHX]       0.00
 12   78.20                      []       0.05
 13   15.00                      []       0.00
 14   34.40                   [JFK]       0.05
 15   -0.40                      []       0.01
 16   31.60            [2024-06-26]       0.05
 17  120.00                      []       0.00
 18  980.20 [BOS, 2024-01-10 13:00]       0.05
 19   62.50                   [ATL]       0.05
 20    5.64                      []       0.01
```

The answer key has `20` questions. Nine of them also need a word in `answer_text`, such as `DEN` for the airport with the largest temperature range or `2024-06-26` for the hottest day in Atlanta.

`is_correct` compares an answer with the key. The number must be within the allowed difference, and every required word must appear in the text.

```python
def is_correct(question, answer):
    number = answer.get("answer_number")
    text = (answer.get("answer_text") or "").lower()
    number_ok = number is not None and abs(number - question["number"]) <= question["tolerance"] + 1e-9
    words_ok = all(word.lower() in text for word in question["words"])
    return number_ok and words_ok
```

### Running All Questions

The next script asks all 20 questions in both versions, one after the other, so the agent runs 40 times. For each run, it saves the result, the number of SQL queries and errors, the cost and the time, and it keeps every SQL query in a second list.

```python
runs, queries = [], []
started = time.time()
for q in questions:
    for use_skill in (False, True):
        result = await ask_agent(q["question"], use_skill)
        errors = sum(1 for entry in result["queries"] if entry["error_type"])
        runs.append({
            "question_id": q["id"], "with_skill": use_skill,
            "correct": is_correct(q, result["answer"]),
            "sql_queries": len(result["queries"]), "sql_errors": errors,
            "skill_loaded": result["skill_loaded"], "cost_usd": result["cost_usd"],
            "seconds": result["seconds"],
            "answer_number": result["answer"].get("answer_number"),
            "answer_text": result["answer"].get("answer_text", ""),
        })
        for attempt, entry in enumerate(result["queries"], 1):
            queries.append({"question_id": q["id"], "with_skill": use_skill, "attempt": attempt,
                            "sql_text": entry["sql_text"], "error_type": entry["error_type"] or ""})
    without, with_skill = runs[-2], runs[-1]
    print(f"Q{q['id']:>2}  without skill: {'right' if without['correct'] else 'WRONG'}, {without['sql_errors']} errors"
          f"  |  with skill: {'right' if with_skill['correct'] else 'WRONG'}, {with_skill['sql_errors']} errors")

runs = pd.DataFrame(runs)
queries = pd.DataFrame(queries)
print(f"\n{len(runs)} agent runs and {len(queries)} SQL queries in {(time.time() - started) / 60:.1f} minutes, "
      f"${runs['cost_usd'].sum():.2f} in total")
```

**Output:**

```
Q 1  without skill: right, 0 errors  |  with skill: right, 0 errors
Q 2  without skill: right, 0 errors  |  with skill: right, 0 errors
Q 3  without skill: right, 0 errors  |  with skill: right, 0 errors
Q 4  without skill: right, 4 errors  |  with skill: right, 0 errors
Q 5  without skill: right, 2 errors  |  with skill: right, 0 errors
Q 6  without skill: right, 0 errors  |  with skill: right, 0 errors
Q 7  without skill: right, 1 errors  |  with skill: right, 0 errors
Q 8  without skill: right, 0 errors  |  with skill: right, 0 errors
Q 9  without skill: right, 0 errors  |  with skill: right, 0 errors
Q10  without skill: right, 2 errors  |  with skill: right, 2 errors
Q11  without skill: right, 0 errors  |  with skill: right, 0 errors
Q12  without skill: right, 1 errors  |  with skill: right, 0 errors
Q13  without skill: right, 2 errors  |  with skill: right, 0 errors
Q14  without skill: right, 0 errors  |  with skill: right, 0 errors
Q15  without skill: right, 2 errors  |  with skill: right, 0 errors
Q16  without skill: right, 1 errors  |  with skill: right, 0 errors
Q17  without skill: right, 0 errors  |  with skill: right, 0 errors
Q18  without skill: right, 0 errors  |  with skill: right, 0 errors
Q19  without skill: right, 0 errors  |  with skill: right, 0 errors
Q20  without skill: right, 1 errors  |  with skill: right, 0 errors

40 agent runs and 72 SQL queries in 6.4 minutes, $0.49 in total
```

All 40 runs ended with the right answer. Without the skill, at least one SQL query failed in `9` of the 20 questions, while with the skill only question 10 had failed queries. The whole test took `6.4` minutes and cost `$0.49` for `72` SQL queries.


## Storing the Results in GridDB

The two DataFrames go into the containers that we created at the start.

```python
insert_rows("skill_test_runs", runs)
insert_rows("agent_queries", queries)
```

**Output:**

```
skill_test_runs: inserted 40 / 40 rows
agent_queries: inserted 72 / 72 rows
```

GridDB now holds the `40` runs and all `72` SQL queries of the agent.


## Comparing the Results with SQL

The first query adds up the runs of each version.

```python
summary = sql_df("""
    SELECT with_skill,
           SUM(CASE WHEN correct = TRUE THEN 1 ELSE 0 END) AS correct_answers,
           SUM(sql_queries) AS queries,
           SUM(sql_errors) AS errors,
           SUM(CASE WHEN sql_errors = 0 THEN 1 ELSE 0 END) AS questions_without_error,
           ROUND(SUM(cost_usd), 2) AS cost_usd,
           ROUND(AVG(seconds), 1) AS avg_seconds
    FROM skill_test_runs
    GROUP BY with_skill
    ORDER BY with_skill
""")
# JDBC returns BOOL values as Java objects, so we turn them into Python True and False.
summary["with_skill"] = summary["with_skill"].map(bool)
print(summary.to_string(index=False))
```

**Output:**

```
 with_skill  correct_answers  queries  errors  questions_without_error  cost_usd  avg_seconds
      False               20       50      16                       11      0.26         11.8
       True               20       22       2                       19      0.23          7.3
```

Both versions answered all `20` questions correctly, so the skill did not change the final answers. It changed the way to get there. With the skill, the agent sent `22` SQL queries instead of `50`, ran into `2` errors instead of `16`, and needed `7.3` seconds per question instead of `11.8`. The total cost fell from `$0.26` to `$0.23`. The saving is smaller than the drop in queries, partly because every run with the skill adds the 543 words of the skill and one more tool call.

The next query shows the errors and the correct answers for each question.

```python
by_question = sql_df("""
    SELECT question_id,
           SUM(CASE WHEN with_skill = FALSE THEN sql_errors ELSE 0 END) AS errors_without,
           SUM(CASE WHEN with_skill = TRUE THEN sql_errors ELSE 0 END) AS errors_with,
           SUM(CASE WHEN with_skill = FALSE AND correct = TRUE THEN 1 ELSE 0 END) AS right_without,
           SUM(CASE WHEN with_skill = TRUE AND correct = TRUE THEN 1 ELSE 0 END) AS right_with
    FROM skill_test_runs
    GROUP BY question_id
    ORDER BY question_id
""")
print(by_question.to_string(index=False))
```

**Output:**

```
 question_id  errors_without  errors_with  right_without  right_with
           1               0            0              1           1
           2               0            0              1           1
           3               0            0              1           1
           4               4            0              1           1
           5               2            0              1           1
           6               0            0              1           1
           7               1            0              1           1
           8               0            0              1           1
           9               0            0              1           1
          10               2            2              1           1
          11               0            0              1           1
          12               1            0              1           1
          13               2            0              1           1
          14               0            0              1           1
          15               2            0              1           1
          16               1            0              1           1
          17               0            0              1           1
          18               0            0              1           1
          19               0            0              1           1
          20               1            0              1           1
```

The errors without the skill come from nine questions, and question 4, the weekday question from our test, is the worst with `4` failed queries. With the skill, question 10 is the only one with errors. Every question shows `1` in both answer columns, so both versions answered each of them correctly.

The last query groups the failed queries by their type of error.

```python
error_types = sql_df("""
    SELECT error_type, with_skill, COUNT(*) AS times
    FROM agent_queries
    WHERE error_type <> ''
    GROUP BY error_type, with_skill
    ORDER BY times DESC
""")
error_types["with_skill"] = error_types["with_skill"].map(bool)
print(error_types.to_string(index=False))
```

**Output:**

```
                                                    error_type  with_skill  times
                                              Unknown function       False      4
               Grouping key must be column or column reference       False      4
Parse SQL failed, reason = Subquery in FROM must have an alias       False      4
     Parse SQL failed, reason = Syntax error at or near "FROM"       False      2
     Parse SQL failed, reason = Syntax error at or near "drop"        True      1
                       Parse SQL failed, reason = Unknown type       False      1
                          Too many window functions are found.        True      1
                          Too many window functions are found.       False      1
```

Without the skill, three kinds of error happened four times each: functions that GridDB does not have, such as `DAYOFWEEK` and `MOD`, grouping by an expression, and subqueries in `FROM` without an alias. `EXTRACT(... FROM ...)` failed twice, and `CAST(... AS DATE)` once, because GridDB has no `DATE` type. The two errors with the skill both come from question 10, and the skill does not cover either of them. The agent first named a column `drop`, which is a reserved word, and then used two `LAG` window functions in one `SELECT`, which GridDB rejected. It solved the question on its own by renaming the column and then replacing the window functions with a join of each hour to the next one.


## Visualizing the Results

We draw three charts with Matplotlib from the query results above and save them in the `images` folder.

#### Chart 1: SQL Errors for Each Question

The first chart compares the failed queries of the two versions for every question.

```python
x = np.arange(len(by_question))
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - 0.2, by_question["errors_without"], width=0.4, color="tab:orange", label="Without the skill")
ax.bar(x + 0.2, by_question["errors_with"], width=0.4, color="tab:blue", label="With the skill")
ax.set_xticks(x)
ax.set_xticklabels(by_question["question_id"])
ax.set_xlabel("Question")
ax.set_ylabel("Failed SQL queries")
ax.yaxis.get_major_locator().set_params(integer=True)
ax.set_title("Failed SQL queries before the final answer, per question")
ax.legend()
plt.tight_layout()
plt.savefig("images/img3-errors-per-question.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img3-errors-per-question.png">

Orange bars appear in nine questions, and the only blue bar belongs to question 10. The tallest bar is question 4, where the agent without the skill needed four failed queries before it found a form that GridDB accepts.

#### Chart 2: Queries, Cost and Time

The second chart puts the totals of the two versions next to each other: the number of SQL queries, the total cost and the average time per question.

```python
labels = ["Without the skill", "With the skill"]
totals = summary.set_index("with_skill").reindex([False, True])
colors = ["tab:orange", "tab:blue"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
for ax, column, title in zip(axes, ["queries", "cost_usd", "avg_seconds"],
                             ["SQL queries for 20 questions", "Total cost (USD)", "Average seconds per question"]):
    bars = ax.bar(labels, totals[column], color=colors)
    ax.bar_label(bars, fmt="%g", padding=3)
    ax.set_title(title)
    ax.set_ylim(0, totals[column].max() * 1.2)
plt.tight_layout()
plt.savefig("images/img4-queries-cost-time.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img4-queries-cost-time.png">

With the skill, the agent sent `22` queries instead of `50`, spent `$0.23` instead of `$0.26` and needed `7.3` seconds per question instead of `11.8`. The number of queries falls by more than half, while the cost falls by about 12 percent.

#### Chart 3: The Errors without the Skill

The third chart counts the types of error the agent ran into without the skill.

```python
without = (error_types[error_types["with_skill"] == False]
           .groupby("error_type")["times"].sum().sort_values())

fig, ax = plt.subplots(figsize=(11, 0.5 * len(without) + 1.5))
bars = ax.barh(without.index, without.values, color="tab:orange")
ax.bar_label(bars, padding=3)
ax.set_xlabel("Times the error happened")
ax.set_title("GridDB errors the agent ran into without the skill")
plt.tight_layout()
plt.savefig("images/img5-error-types.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img5-error-types.png">

The chart shows only the runs without the skill. The three most frequent problems, with four errors each, are all rules that the skill explains: the replacements for missing functions, grouping by an alias, and the alias that every subquery in `FROM` needs.


## Conclusion

In this article, we stored a year of hourly weather data from ten US airports in GridDB Cloud and built a SQL agent with the Claude Agent SDK. A skill of `543` words with the rules of GridDB SQL changed how the agent worked, although not what it answered. Both versions got all 20 questions right, but with the skill the agent needed `22` queries instead of `50`, failed `2` times instead of `16` and answered in `7.3` seconds instead of `11.8`. The two remaining errors came from GridDB rules that the skill does not mention yet.

You can extend the skill each time the agent meets a new rule, for example with the reserved word `drop` and the error for two window functions in one `SELECT` from question 10. The same method works for any database with its own SQL rules, and if you keep the runs of the agent in GridDB, a few queries tell you whether a new version of the skill helps.

The notebook, which includes the full text of the skill, and the weather files are in my [GridDB tutorials repository on GitHub](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Creating%20a%20Claude%20Agent%20Skill%20for%20GridDB%20SQL%20Queries). When something in GridDB does not work as expected, Stack Overflow questions with the `griddb` tag reach the GridDB engineers.
