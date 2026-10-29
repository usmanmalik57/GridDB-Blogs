River gauges record the water level of a river every 15 minutes. When heavy rain falls upstream, these readings can warn you about a flood days before it reaches a city downstream. However, combining thousands of readings from several gauges into a reliable two-day forecast is difficult to do manually. You can automate this forecasting process using a database like [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) to store the gauge readings, a time series model like Chronos-2 to forecast the river level, and an AI model like [Claude](https://platform.claude.com/docs/en/models/overview) to explain each forecast in a flood-risk report that people can act on.

In this article, we will develop an AI-based river floods forcasting system using GridDB Cloud, Amazon's [Chronos-2](https://huggingface.co/amazon/chronos-2) model, and the Claude API from [Anthropic](https://www.anthropic.com/). You will download six months of water level readings from seven gauges on the Cedar River in Minnesota and Iowa, recorded every 15 minutes. This period includes the September 2016 flood, when the river at Cedar Rapids rose almost 10 feet above flood level. You will store the readings in GridDB time series containers and convert them to hourly levels with a SQL query. Next, you will use Chronos-2 to forecast the water level at Cedar Rapids for the next 48 hours, once with the Cedar Rapids gauge alone and once with four upstream gauges added. We will store the forecasts back in GridDB and evaluate them with SQL. Finally, you will use Claude to write a flood-risk report, answer questions about the forecasts, and create matplotlib charts.

**Prerequisites**:
Before running the code, you need the following:

- A GridDB Cloud account. You can get GridDB Cloud from the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo), where you can choose between a free plan for testing and a paid plan that charges you by usage. You can follow this [guide to signing up on the Azure Marketplace](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/), and then use the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) to create a database user and add your IP address to the whitelist.
- An [Anthropic API key](https://platform.claude.com/). You can get one from the Anthropic console.
- Java on your machine. We use the GridDB JDBC driver to run SQL queries, and since the driver is a Java library, you need Java installed along with the driver's jar files. You can download the jar files from the GridDB Cloud dashboard, as explained in the JDBC section.

You can connect to GridDB Cloud from Python using the Web API, the JDBC driver, or the native GridDB client. In this article, we use the Web API to insert the gauge readings since it does not require any installation, and the JDBC driver to run SQL queries on the stored data.

Note: You can find the code for this article in my [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Flood%20Forecasting%20with%20Claude%20and%20GridDB).

## Installing and Importing Required Libraries

Run the following script to install the Python libraries for this article. We use `python-dotenv` to load the credentials from the `.env` file and `anthropic` to call the Claude API. The `JPype1` and `jaydebeapi` libraries connect Python to the GridDB JDBC driver. The `chronos-forecasting` library contains the Chronos-2 model, and we use `cartopy` to draw a map in the charts section.

```
!pip install python-dotenv
!pip install anthropic
!pip install JPype1
!pip install jaydebeapi
!pip install chronos-forecasting
!pip install cartopy
```

Next, import the libraries we will use in this article:

```python
import os
import re
import glob
import json
import base64
import urllib.parse

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jpype
import jaydebeapi
import anthropic
from chronos import Chronos2Pipeline

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```

## Downloading River Gauge Readings from USGS

We will use water level readings from the [USGS Water Data API](https://api.waterdata.usgs.gov/). This API publishes data from thousands of stream gauges run by the U.S. Geological Survey (USGS), and you can call it without an API key. We will download readings from seven gauges on the Cedar River, from Austin, Minnesota, to Cedar Rapids, Iowa. For each gauge, we download the gage height, which is the water level in feet (parameter code `00065`). The gauges record a reading every 15 minutes, and we download the readings from May 1 to October 31, 2016. This period includes two floods: a small rise in late August and a large flood in late September.

The `GAUGES` dictionary in the script below lists the gauges from upstream to downstream. For each gauge, it stores the USGS site number and the National Weather Service ID. The `get_readings()` function calls the `continuous` collection of the API, which contains the 15-minute readings. It returns the readings of one gauge as a Pandas DataFrame with a timestamp column (`ts`) and a water level column (`stage_ft`).

```python
GAUGES = {
    "austin":       ("05457000", "ASNM5"),
    "charles_city": ("05457700", "CCYI4"),
    "janesville":   ("05458500", "JANI4"),
    "waterloo":     ("05464000", "ALOI4"),
    "vinton":       ("05464315", "VINI4"),
    "palo":         ("05464420", "PLOI4"),
    "cedar_rapids": ("05464500", "CIDI4"),
}

def get_readings(site_id, start="2016-05-01T00:00:00Z", end="2016-10-31T23:59:59Z"):
    url = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
    params = {
        "monitoring_location_id": f"USGS-{site_id}",
        "parameter_code": "00065",
        "datetime": f"{start}/{end}",
        "properties": "time,value",
        "skipGeometry": "true",
        "limit": 50000,
        "f": "json",
    }
    response = requests.get(url, params=params)
    rows = [feature["properties"] for feature in response.json()["features"]]
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df["stage_ft"] = df["value"].astype(float)
    return df[["ts", "stage_ft"]].sort_values("ts").reset_index(drop=True)

readings = {}
for gauge, (site_id, nws_id) in GAUGES.items():
    readings[gauge] = get_readings(site_id)
    print(f"{gauge}: {len(readings[gauge])} readings")
```

**Output:**

```
austin: 17664 readings
charles_city: 17639 readings
janesville: 15901 readings
waterloo: 17664 readings
vinton: 15772 readings
palo: 17385 readings
cedar_rapids: 17651 readings
```

The above output shows that the Austin and Waterloo gauges returned all `17,664` readings for the six months, one for every 15 minutes. The Janesville and Vinton gauges are missing about 10% of their readings (`1,763` and `1,892`). Most of these gaps last from a few days to two weeks and occur during the summer. We will fill them later, when we convert the readings to hourly levels in GridDB.

To get a first look at the data, the following script merges the readings of all seven gauges into a single DataFrame. The DataFrame has one row per 15-minute time step, and we save it to a CSV file.

```python
dataset = pd.concat([df.set_index("ts")["stage_ft"].rename(gauge) for gauge, df in readings.items()], axis=1)
dataset = dataset.reset_index()
dataset.to_csv("cedar_river_gauges_2016.csv", index=False)

print(dataset.shape)
dataset.head()
```

**Output:**

<img src="images\img1-cedar-river-readings.png">

The dataset contains `17,664` rows and one water level column for each gauge, from upstream to downstream. The first rows were recorded at midnight on May 1. At that time, the readings range from `2.49` feet at Janesville to `7.01` feet at Waterloo, well below the flood stages we retrieve next. Note that each gauge measures the water level from its own reference point. Therefore, you can only compare the readings of a gauge with the flood stages of the same gauge.

### Getting the Flood Stages from the National Weather Service

The National Weather Service (NWS) defines four flood levels for each gauge it forecasts: action stage, flood stage, moderate flood stage, and major flood stage. The script below retrieves these levels for our seven gauges from the [National Water Prediction Service API](https://api.water.noaa.gov/nwps/v1/docs/). It also retrieves the name, latitude, and longitude of each gauge.

```python
gauge_rows = []
for gauge, (site_id, nws_id) in GAUGES.items():
    info = requests.get(f"https://api.water.noaa.gov/nwps/v1/gauges/{nws_id}").json()
    stages = {name: category["stage"] for name, category in info["flood"]["categories"].items()}
    gauge_rows.append({
        "gauge": gauge,
        "site_id": site_id,
        "name": info["name"],
        "latitude": info["latitude"],
        "longitude": info["longitude"],
        "action_ft": stages["action"],
        "flood_ft": stages["minor"],
        "moderate_ft": stages["moderate"],
        "major_ft": stages["major"],
    })

# The service uses -9999 when a gauge has no level for a category
gauges = pd.DataFrame(gauge_rows).replace(-9999, np.nan)
print(gauges.drop(columns=["site_id", "latitude", "longitude"]).to_string(index=False))
```

**Output:**

```
       gauge                        name  action_ft  flood_ft  moderate_ft  major_ft
      austin     Cedar River near Austin        5.0      10.0          NaN       NaN
charles_city Cedar River at Charles City        9.0      12.0         15.0      18.0
  janesville   Cedar River at Janesville       10.0      13.0         15.0      18.0
    waterloo     Cedar River at Waterloo        8.5      13.0         19.0      21.0
      vinton       Cedar River at Vinton       14.0      15.0         18.0      19.0
        palo         Cedar River at Palo       11.0      12.5         15.5      17.0
cedar_rapids Cedar River at Cedar Rapids       10.0      12.0         14.0      16.0
```

The output shows that each gauge has different flood levels, since the river channel is different at each location. For example, Cedar Rapids reaches flood stage at `12` feet and major flood stage at `16` feet. Waterloo reaches flood stage at `13` feet and major flood stage at `21` feet. The Austin gauge does not have moderate and major flood levels, so these values are empty.

## Storing the Readings in GridDB

In this section, you will see how to store the gauge readings and flood stages in GridDB Cloud. For this step, we talk to the database over the Web API. It works with plain HTTP calls, so `requests` is the only library it needs.

### Creating a GridDB Connection

We load the data through the **Web API** because it needs nothing beyond your credentials. The script below sends a test request to your GridDB Cloud instance. It reads the credentials from the `azure_base_url`, `azure_username`, and `azure_password` variables in your `.env` file.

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

The `200` response means GridDB Cloud accepted our credentials. If you get a different code, the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) explains the usual fixes, such as adding your IP address to the allowlist.

### Creating the Containers

GridDB stores data in containers, and it has two container types. A collection works like a regular table. A time series container uses a timestamp as its row key and is designed for data recorded over time, such as sensor readings. In GridDB, it is common to store the readings of each sensor in a separate container. Therefore, the following script creates one time series container for each gauge. Each container has two columns: the timestamp `ts`, which is the row key, and the water level `stage_ft`.

```python
url = f"{base_url}/containers"

for gauge in GAUGES:
    payload = json.dumps({
        "container_name": f"gauge_{gauge}",
        "container_type": "TIME_SERIES",
        "rowkey": True,
        "columns": [
            {"name": "ts", "type": "TIMESTAMP"},
            {"name": "stage_ft", "type": "DOUBLE"},
        ]
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"gauge_{gauge} - Status Code: {response.status_code}")
```

**Output:**

```
gauge_austin - Status Code: 201
gauge_charles_city - Status Code: 201
gauge_janesville - Status Code: 201
gauge_waterloo - Status Code: 201
gauge_vinton - Status Code: 201
gauge_palo - Status Code: 201
gauge_cedar_rapids - Status Code: 201
```

The `201` status codes confirm the seven time series containers have been created successfully.

Next, we store the flood stages in a collection named `river_gauges`, with one row per gauge. To create a container, GridDB needs the name and data type of each column. The script below maps the Pandas DataFrame column types to GridDB data types and creates the `river_gauges` container.

```python
# Mapping pandas dtypes to GridDB types
type_mapping = {
    "int64":      "LONG",
    "float64":    "DOUBLE",
    "bool":       "BOOL",
    "datetime64": "TIMESTAMP",
    "object":     "STRING",
    "category":   "STRING",
}

columns = []
for col, dtype in gauges.dtypes.items():
    columns.append({"name": col, "type": type_mapping.get(str(dtype), "STRING")})
print(columns)

payload = json.dumps({
    "container_name": "river_gauges",
    "container_type": "COLLECTION",
    "rowkey": True,
    "columns": columns
})
response = requests.post(url, headers=headers, data=payload)
print(f"river_gauges - Status Code: {response.status_code}")
```

**Output:**

```
[{'name': 'gauge', 'type': 'STRING'}, {'name': 'site_id', 'type': 'STRING'}, {'name': 'name', 'type': 'STRING'}, {'name': 'latitude', 'type': 'DOUBLE'}, {'name': 'longitude', 'type': 'DOUBLE'}, {'name': 'action_ft', 'type': 'DOUBLE'}, {'name': 'flood_ft', 'type': 'DOUBLE'}, {'name': 'moderate_ft', 'type': 'DOUBLE'}, {'name': 'major_ft', 'type': 'DOUBLE'}]
river_gauges - Status Code: 201
```

The output lists the GridDB data type of each column. The `gauge` column comes first, so it serves as the row key. The `201` status code confirms the `river_gauges` container has been created successfully.

### Inserting the Readings

Now we can fill the containers. GridDB rejects NaN values, so the `format_row()` function replaces them with `None`. The `insert_rows()` function uploads 10,000 rows per request, which keeps every request small. Before inserting the readings of a gauge, we convert its timestamps to ISO 8601 strings, which GridDB stores as `TIMESTAMP` values.

```python
def format_row(row):
    formatted = []
    for item in row:
        if pd.isna(item):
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
    rows = [format_row(row) for row in df.values.tolist()]
    total_inserted = 0
    for i in range(0, len(rows), batch_size):
        response = requests.put(url, headers=headers, data=json.dumps(rows[i:i + batch_size]))
        if response.status_code != 200:
            print(f"Batch starting at {i} failed: {response.status_code} - {response.text}")
            break
        total_inserted += response.json().get("count", 0)
    print(f"{container_name}: inserted {total_inserted} / {len(rows)} rows")

for gauge, df in readings.items():
    rows = df.copy()
    # GridDB reads a TIMESTAMP from an ISO 8601 string ending in Z
    rows["ts"] = rows["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    insert_rows(f"gauge_{gauge}", rows)

insert_rows("river_gauges", gauges)
```

**Output:**

```
gauge_austin: inserted 17664 / 17664 rows
gauge_charles_city: inserted 17639 / 17639 rows
gauge_janesville: inserted 15901 / 15901 rows
gauge_waterloo: inserted 17664 / 17664 rows
gauge_vinton: inserted 15772 / 15772 rows
gauge_palo: inserted 17385 / 17385 rows
gauge_cedar_rapids: inserted 17651 / 17651 rows
river_gauges: inserted 7 / 7 rows
```

GridDB now holds all `119,676` readings and the `7` gauge rows. The inserted count of each container equals the number of rows in its DataFrame.

## Querying the Readings with SQL over JDBC

Now that the readings are in GridDB, we move to JDBC for the SQL queries. The Web API, JDBC, and the native client can each write and read data on their own. We split the work between two of them to show both: the Web API created the containers and loaded the readings, and JDBC runs every query from here on. If you prefer to stay with REST, the Web API can also run the same `SELECT` statements through its SQL endpoint.

Before connecting over JDBC, you need four things:

- **Driver jar files.** In the GridDB Cloud dashboard, open the Support page and use the library and plugin download link. Copy the jars from the `JDBC` folder of that download into a `jars` folder beside your notebook.
- **The notification provider URL.** It is on the cluster Overview page, labeled "Notification Provider URL for external connection". The driver uses this URL to locate the cluster. We keep it in `.env` together with the cluster and database names.
- **`connectionRoute=PUBLIC`.** This parameter in the JDBC URL makes the driver connect over the cluster's public route instead of its internal network.
- **Your IP on the GRIDDB ACCESS tab.** On the **GRIDDB ACCESS** tab, add your machine's IP address to the Network Access list. The WEBAPI ACCESS tab, which covers the Web API, keeps its own separate list.

If you get stuck, the GridDB blog has a [guide to reaching GridDB Cloud from your local machine](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) and a [JayDeBeApi tutorial](https://griddb.net/en/blog/using-python-to-interface-with-griddb-via-jdbc-with-jaydebeapi/). The [GridDB SQL reference](https://docs.griddb.net/sqlreference/sql-commands-supported/) lists the supported commands.

### Opening the JDBC Connection

The following script opens the JDBC connection. It adds the four core jar files to the class path and starts the Java virtual machine (JVM) that runs the driver. We set the JVM time zone to UTC so timestamps come back unchanged. The provider URL contains a query string of its own, which is why we URL-encode it before placing it inside the JDBC URL. The `sql_df()` function executes a query and converts the result into a Pandas DataFrame. As a first test, the loop prints how many readings each gauge container holds, along with its earliest and latest timestamp.

```python
# The GridDB JDBC driver is a set of jar files downloaded from the Cloud dashboard.
# We put the four core jars on the class path and leave out the two call-logging jars,
# which expect an extra logging library we do not need here.
jars = [j for j in glob.glob(os.path.join("jars", "*.jar")) if "call-logging" not in j]

cluster = os.environ.get("azure_cluster_name")
database = os.environ.get("azure_database")
provider = os.environ.get("azure_provider_url")

# We start the JVM once, pinned to UTC so timestamps read back exactly as they were stored.
if not jpype.isJVMStarted():
    jpype.startJVM(jpype.getDefaultJVMPath(), "-Duser.timezone=UTC", classpath=jars)

# The provider URL carries its own query string, so it has to be URL encoded.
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

def sql_df(query):
    cur = conn.cursor()
    cur.execute(query)
    cols = [str(d[0]) for d in cur.description]
    # GridDB returns text values as Java strings, so we cast them to Python strings.
    data = [[(None if v is None else v if isinstance(v, (int, float)) else str(v))
             for v in row] for row in cur.fetchall()]
    cur.close()
    return pd.DataFrame(data, columns=cols)

for gauge in GAUGES:
    counts = sql_df(f"SELECT COUNT(*) AS n, MIN(ts) AS first_reading, MAX(ts) AS last_reading FROM gauge_{gauge}")
    print(f"gauge_{gauge}", counts["n"][0], counts["first_reading"][0], counts["last_reading"][0])
```

**Output:**

```
gauge_austin 17664 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_charles_city 17639 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_janesville 15901 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_waterloo 17664 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_vinton 15772 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_palo 17385 2016-05-01 00:00:00 2016-10-31 23:45:00
gauge_cedar_rapids 17651 2016-05-01 00:00:00 2016-10-31 23:45:00
```

The row counts match the number of rows we inserted. Every container holds readings from 00:00 on May 1 to 23:45 on October 31, 2016. So JDBC is reading the same containers that the Web API created and filled.

### Resampling the Readings to Hourly Levels

Chronos-2 needs a regular time series without missing values. Hourly levels are enough to forecast the river two days ahead, and GridDB SQL provides the `GROUP BY RANGE` clause for this purpose. `GROUP BY RANGE(ts) EVERY(1, HOUR)` divides the readings into one-hour buckets, and `AVG` returns the average water level of each bucket. The `FILL(LINEAR)` option fills the hours without readings with a straight line between the hours before and after the gap. This takes care of the missing readings at Janesville and Vinton. You need to specify the time range in the `WHERE` clause so GridDB knows which buckets to create.

The `hourly_levels()` function in the script below runs this query for one gauge. The loop then merges the hourly levels of all seven gauges on the timestamp column.

```python
def hourly_levels(gauge, start, end, hours=1):
    return sql_df(f"""
        SELECT ts, AVG(stage_ft) AS {gauge}
        FROM gauge_{gauge}
        WHERE ts BETWEEN TIMESTAMP('{start}') AND TIMESTAMP('{end}')
        GROUP BY RANGE(ts) EVERY({hours}, HOUR) FILL(LINEAR)
    """)

hourly = None
for gauge in GAUGES:
    levels = hourly_levels(gauge, "2016-05-01T00:00:00Z", "2016-10-31T23:59:59Z")
    hourly = levels if hourly is None else hourly.merge(levels, on="ts")
hourly["ts"] = pd.to_datetime(hourly["ts"])

print(hourly.shape, "| missing values:", int(hourly.isna().sum().sum()))
hourly.head()
```

**Output:**

<img src="images\img2-hourly-levels-from-griddb.png">

You can see that the query returns `4,416` hourly levels for each gauge, one for every hour from May 1 to October 31. There are no missing values. Since each value is the average of the readings within an hour, the hourly levels have more decimal places than the raw readings.

### Finding the Crests of Two Floods

The highest water level a river reaches during a flood is called the crest. The following script finds the crest of each gauge in the August and September floods. The `ORDER BY stage_ft DESC` clause sorts the readings from highest to lowest, and `LIMIT 1` returns only the highest reading. We then calculate how many hours each crest took to reach Cedar Rapids.

```python
events = {"August": ("2016-08-20", "2016-09-05"), "September": ("2016-09-15", "2016-10-10")}

crest_rows = []
for gauge in GAUGES:
    for event, (start, end) in events.items():
        crest = sql_df(f"""
            SELECT ts, stage_ft
            FROM gauge_{gauge}
            WHERE ts BETWEEN TIMESTAMP('{start}T00:00:00Z') AND TIMESTAMP('{end}T00:00:00Z')
            ORDER BY stage_ft DESC, ts
            LIMIT 1
        """)
        crest_rows.append({"gauge": gauge, "event": event,
                           "crest_ft": crest["stage_ft"][0], "crest_time": pd.to_datetime(crest["ts"][0])})
crests = pd.DataFrame(crest_rows)

# How many hours each crest needed to reach Cedar Rapids
cedar_rapids_crest = crests[crests["gauge"] == "cedar_rapids"].set_index("event")["crest_time"]
crests["hours_to_cedar_rapids"] = ((crests["event"].map(cedar_rapids_crest) - crests["crest_time"])
                                   .dt.total_seconds() / 3600).round(1)

print(crests.to_string(index=False))
```

**Output:**

```
       gauge     event  crest_ft          crest_time  hours_to_cedar_rapids
      austin    August      6.37 2016-08-25 06:45:00                  123.8
      austin September     19.50 2016-09-23 08:30:00                  103.0
charles_city    August     12.96 2016-08-25 10:15:00                  120.2
charles_city September     21.00 2016-09-24 04:45:00                   82.8
  janesville    August     11.37 2016-08-27 06:00:00                   76.5
  janesville September     16.27 2016-09-24 05:45:00                   81.8
    waterloo    August     12.44 2016-08-28 00:45:00                   57.8
    waterloo September     22.95 2016-09-24 21:00:00                   66.5
      vinton    August     12.96 2016-08-29 11:15:00                   23.2
      vinton September     21.80 2016-09-26 13:30:00                   26.0
        palo    August     11.37 2016-08-30 08:45:00                    1.8
        palo September     18.07 2016-09-27 08:45:00                    6.8
cedar_rapids    August     10.18 2016-08-30 10:30:00                    0.0
cedar_rapids September     21.97 2016-09-27 15:30:00                    0.0
```

The above output shows that both floods moved down the river in the same order, from Austin to Cedar Rapids. In August, the crest took `57.8` hours to travel from Waterloo to Cedar Rapids and `23.2` hours from Vinton. In September, the same trips took `66.5` and `26.0` hours. At Cedar Rapids, the September crest reached `21.97` feet at 15:30 UTC on September 27. This is almost 10 feet above flood stage and `11.79` feet higher than the August crest of `10.18` feet. These travel times explain why the upstream gauges help with the forecast. The water that passes Waterloo reaches Cedar Rapids two to three days later.

## Forecasting River Levels with Chronos-2

[Chronos-2](https://huggingface.co/amazon/chronos-2) is a time series forecasting model that Amazon [released in October 2025](https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting). In a [previous article](https://www.griddb.net/en/blog/time-series-classification-with-amazon-chronos-model-with-griddb/), we used the first Chronos model to forecast electricity production from a single time series. Chronos-2 can also use covariates, which are other time series that help explain the series you want to forecast. It is a pretrained model, so you do not need to train it on your own data.

In this section, we forecast the water level at Cedar Rapids twice. First, we use the Cedar Rapids readings alone. Then, we add the upstream gauges as covariates.

### Loading the Chronos-2 Model

The `Chronos2Pipeline.from_pretrained()` method downloads the Chronos-2 model from Hugging Face the first time you call it. Chronos-2 is small enough to run on a CPU, so we load it with `device_map="cpu"`.

```python
pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
print(f"Parameters: {sum(p.numel() for p in pipeline.model.parameters()):,}")
```

**Output:**

```
Parameters: 119,477,664
```

The output shows that Chronos-2 has `119,477,664` parameters, about 120 million. We ran the code in this article on a 16-core CPU without a GPU. Each forecast took less than one and a half seconds.

### Forecasting from the Cedar Rapids Gauge Alone

The `forecast()` function in the script below takes an issue time, which is the time the forecast is made. It returns a forecast for the next 48 hours. The function creates a DataFrame in the format the `predict_df()` method expects. This DataFrame has a `timestamp` column, an `item_id` column that identifies the time series, and a `target` column with the values to forecast. In our case, the target is the hourly level at Cedar Rapids. Only the rows up to the issue time are passed to the model as context.

Chronos-2 returns quantiles instead of a single value. The median (`q50`) is the forecast itself. The 10th and 90th percentiles (`q10` and `q90`) define a range that should contain the actual level 80% of the time. We will use the `upstream` parameter of the `forecast()` function in the next section.

We make the first forecast at 12:00 UTC on September 24, 2016. At that time, the river at Cedar Rapids was still below its 10-foot action stage. However, the Waterloo gauge, about two and a half days upstream, was already above its major flood stage. The script prints the forecast for every 6 hours along with the actual water level.

```python
HORIZON = 48
UPSTREAM = ["austin", "charles_city", "janesville", "waterloo"]

def forecast(issue_time, upstream=None):
    issue_time = pd.Timestamp(issue_time)
    data = pd.DataFrame({"timestamp": hourly["ts"], "target": hourly["cedar_rapids"]})
    for gauge in upstream or []:
        # The level this gauge showed 48 hours earlier
        data[gauge] = hourly[gauge].shift(HORIZON)
    data["item_id"] = "cedar_rapids"

    context = data[data["timestamp"] <= issue_time].dropna()
    future = None
    if upstream:
        end = issue_time + pd.Timedelta(hours=HORIZON)
        future = data[(data["timestamp"] > issue_time) & (data["timestamp"] <= end)].drop(columns="target")

    pred = pipeline.predict_df(context, future_df=future, prediction_length=HORIZON,
                               quantile_levels=[0.1, 0.5, 0.9], id_column="item_id",
                               timestamp_column="timestamp", target="target")
    pred = pred.rename(columns={"timestamp": "valid_time", "0.1": "q10", "0.5": "q50", "0.9": "q90"})
    pred = pred[["valid_time", "q10", "q50", "q90"]]
    # Chronos-2 returns 32-bit floats; we store them as regular floats with two decimals, like the readings
    pred[["q10", "q50", "q90"]] = pred[["q10", "q50", "q90"]].astype("float64").round(2)
    return pred

ISSUE_TIME = pd.Timestamp("2016-09-24 12:00")
observed = hourly.set_index("ts")["cedar_rapids"]

river_only = forecast(ISSUE_TIME)
river_only["observed"] = river_only["valid_time"].map(observed)
print("Level at the forecast time:", round(observed[ISSUE_TIME], 2))
print(river_only.iloc[5::6].round(2).to_string(index=False))
```

**Output:**

```
Level at the forecast time: 9.66
         valid_time  q10  q50   q90  observed
2016-09-24 18:00:00 9.51 9.69  9.90      9.75
2016-09-25 00:00:00 9.47 9.75 10.05      9.81
2016-09-25 06:00:00 9.49 9.83 10.18     10.14
2016-09-25 12:00:00 9.38 9.84 10.34     10.71
2016-09-25 18:00:00 9.25 9.85 10.41     12.02
2016-09-26 00:00:00 9.16 9.86 10.69     14.64
2016-09-26 06:00:00 9.01 9.89 10.84     17.11
2016-09-26 12:00:00 8.92 9.86 10.98     18.98
```

The above output shows that the forecast based on the Cedar Rapids gauge alone does not predict a flood. The level at the issue time is `9.66` feet, and the median forecast stays between `9.69` and `9.89` feet for the next two days. Even the 90th percentile stays below 11 feet. However, the actual level reached `18.98` feet by 12:00 UTC on September 26. This is more than 9 feet above the forecast and well above the 16-foot major flood stage.

### Adding the Upstream Gauges

Chronos-2 supports two types of covariates. Past covariates are only known up to the issue time. Known future covariates also have a value for every hour of the forecast, such as a weather forecast or a holiday calendar. We can turn the upstream gauge readings into known future covariates.

As the crest table showed, the Austin, Charles City, Janesville, and Waterloo gauges are all more than two days upstream of Cedar Rapids. If we shift the readings of these gauges by 48 hours, the value for each forecast hour is the reading the gauge recorded two days earlier. This reading is already stored in GridDB at the issue time. We do not use the Vinton and Palo gauges, since they are less than two days upstream. Their shifted readings would describe water that has already passed Cedar Rapids.

In the `forecast()` function, the `hourly[gauge].shift(HORIZON)` line shifts the readings by 48 hours. The shifted columns are passed in the context along with the Cedar Rapids levels, so Chronos-2 can see how they moved together in the past. The rows for the next 48 hours are passed as `future_df`.

```python
with_upstream = forecast(ISSUE_TIME, upstream=UPSTREAM)
with_upstream["observed"] = with_upstream["valid_time"].map(observed)
print(with_upstream.iloc[5::6].round(2).to_string(index=False))
```

**Output:**

```
         valid_time   q10   q50   q90  observed
2016-09-24 18:00:00  9.65 10.12 10.62      9.75
2016-09-25 00:00:00  9.82 10.54 11.58      9.81
2016-09-25 06:00:00  9.95 11.39 13.45     10.14
2016-09-25 12:00:00 10.33 12.07 14.97     10.71
2016-09-25 18:00:00 10.77 13.29 17.69     12.02
2016-09-26 00:00:00 11.69 15.24 20.72     14.64
2016-09-26 06:00:00 12.24 16.19 22.69     17.11
2016-09-26 12:00:00 13.03 17.54 25.13     18.98
```

The output shows a very different forecast once we add the upstream gauges. The median forecast rises from `10.12` feet at 18:00 UTC on September 24 to `17.54` feet at 12:00 UTC on September 26. It is above the 12-foot flood stage by 12:00 UTC on September 25, about six and a half hours before the actual river level. At the end of the forecast window, the actual level of `18.98` feet is within the forecast's 80% range of `13.03` to `25.13` feet. Note that Chronos-2 was never trained on Cedar River data. It finds the relationship between the upstream readings and the Cedar Rapids level from the context we pass to it.

### Running Forecasts Through the Whole Flood

A single forecast does not tell us much about how well a model performs. To compare the two approaches over the whole flood, the script below makes a forecast with each approach every 6 hours from September 22 to September 29. It also adds the actual water level for every forecast hour. Each row in the result is one forecast hour. It contains the model, the issue time, the hour the forecast is for (`valid_time`), the lead time in hours, the three quantiles, and the observed level.

```python
issue_times = pd.date_range("2016-09-22 00:00", "2016-09-29 00:00", freq="6h")

parts = []
for issue_time in issue_times:
    for model, upstream in [("river_only", None), ("with_upstream", UPSTREAM)]:
        part = forecast(issue_time, upstream)
        part.insert(0, "model", model)
        part.insert(0, "issue_time", issue_time)
        parts.append(part)

forecasts = pd.concat(parts, ignore_index=True)
forecasts["lead_hours"] = ((forecasts["valid_time"] - forecasts["issue_time"]).dt.total_seconds() // 3600).astype("int64")
forecasts["observed"] = forecasts["valid_time"].map(observed)
forecasts.insert(0, "forecast_id", np.arange(1, len(forecasts) + 1, dtype="int64"))

print(forecasts.shape)
print(forecasts.groupby("model")["issue_time"].nunique().to_string())
```

**Output:**

```
(2784, 9)
model
river_only       29
with_upstream    29
```

The output shows `29` issue times for each model. This gives `58` forecasts and `2,784` forecast hours in total.

### Storing the Forecasts in GridDB

We also store the forecasts in GridDB, so we can evaluate them with SQL and pass them to Claude later. The script below creates a `river_forecasts` collection with `forecast_id` as the row key and inserts the forecast rows. The two time columns contain ISO 8601 strings, so we set their data type to `TIMESTAMP` manually.

```python
forecast_rows = forecasts[["forecast_id", "issue_time", "valid_time", "lead_hours", "model",
                           "q10", "q50", "q90", "observed"]].copy()
for col in ["issue_time", "valid_time"]:
    forecast_rows[col] = forecast_rows[col].dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

columns = []
for col, dtype in forecast_rows.dtypes.items():
    griddb_type = "TIMESTAMP" if col in ["issue_time", "valid_time"] else type_mapping.get(str(dtype), "STRING")
    columns.append({"name": col, "type": griddb_type})
print([f"{c['name']}:{c['type']}" for c in columns])

payload = json.dumps({
    "container_name": "river_forecasts",
    "container_type": "COLLECTION",
    "rowkey": True,
    "columns": columns
})
response = requests.post(f"{base_url}/containers", headers=headers, data=payload)
print(f"river_forecasts - Status Code: {response.status_code}")

insert_rows("river_forecasts", forecast_rows)
```

**Output:**

```
['forecast_id:LONG', 'issue_time:TIMESTAMP', 'valid_time:TIMESTAMP', 'lead_hours:LONG', 'model:STRING', 'q10:DOUBLE', 'q50:DOUBLE', 'q90:DOUBLE', 'observed:DOUBLE']
river_forecasts - Status Code: 201
river_forecasts: inserted 2784 / 2784 rows
```

In the output, the three quantile columns are stored as `DOUBLE`. Chronos-2 returns 32-bit float values, which our `type_mapping` dictionary does not cover. Therefore, the `forecast()` function converts them to 64-bit floats. Without this conversion, the quantile columns would be stored as strings. The `201` code tells us GridDB created the container, and all `2,784` forecast rows went in.

### Scoring the Forecasts with SQL

With the forecasts stored in GridDB, we can evaluate them with SQL. The first query in the script below calculates the mean absolute error of the median forecast for each model. It also calculates the share of hours in which the actual level was inside the 80% range. The `CASE` expression inside `AVG` returns 1 for each hour inside the range and 0 for the others, so the average gives the share of hours. The second query calculates the mean absolute error for 12-hour blocks of lead time. The lead time is the number of hours between the issue time and the forecast hour.

```python
scores = sql_df("""
    SELECT model,
           COUNT(*) AS forecast_hours,
           ROUND(AVG(ABS(q50 - observed)), 2) AS mean_abs_error_ft,
           ROUND(AVG(CASE WHEN observed BETWEEN q10 AND q90 THEN 1.0 ELSE 0.0 END), 2) AS inside_80_band
    FROM river_forecasts
    GROUP BY model
""")
print(scores.to_string(index=False))

by_lead = sql_df("""
    SELECT model,
           CASE WHEN lead_hours <= 12 THEN '01-12 h'
                WHEN lead_hours <= 24 THEN '13-24 h'
                WHEN lead_hours <= 36 THEN '25-36 h'
                ELSE '37-48 h' END AS lead_time,
           ROUND(AVG(ABS(q50 - observed)), 2) AS mean_abs_error_ft
    FROM river_forecasts
    GROUP BY model, lead_time
    ORDER BY lead_time, model
""")
print()
print(by_lead.pivot(index="lead_time", columns="model", values="mean_abs_error_ft").to_string())
```

**Output:**

```
        model  forecast_hours  mean_abs_error_ft  inside_80_band
   river_only            1392               1.89            0.61
with_upstream            1392               0.85            0.91

model      river_only  with_upstream
lead_time
01-12 h          0.60           0.44
13-24 h          1.31           0.71
25-36 h          2.31           1.01
37-48 h          3.34           1.22
```

The output shows that adding the upstream gauges reduces the mean absolute error from `1.89` feet to `0.85` feet. The actual level also falls inside the 80% range in `91%` of the hours instead of `61%`. The difference between the two models grows with the lead time. In the first 12 hours, the errors are close (`0.60` and `0.44` feet). For lead times of 37 to 48 hours, the river-only error reaches `3.34` feet, almost three times the `1.22` feet of the upstream model.

Average errors do not tell you when a city should start preparing for a flood. For each flood category at Cedar Rapids, the following script finds when the river actually reached that level and when each model first forecast it. It returns the first 15-minute reading at or above each level. It also returns the earliest issue time whose median forecast reached that level.

```python
stages = {"flood": 12, "moderate": 14, "major": 16}

warning_rows = []
for category, level in stages.items():
    reached = sql_df(f"""
        SELECT MIN(ts) AS reached FROM gauge_cedar_rapids
        WHERE stage_ft >= {level} AND ts >= TIMESTAMP('2016-09-20T00:00:00Z')
    """)["reached"][0]
    first = sql_df(f"""
        SELECT model, MIN(issue_time) AS first_warning
        FROM river_forecasts
        WHERE q50 >= {level}
        GROUP BY model
    """)
    for _, row in first.iterrows():
        warning_rows.append({
            "category": f"{category} ({level} ft)",
            "model": row["model"],
            "first_warning": pd.to_datetime(row["first_warning"]),
            "river_reached_it": pd.to_datetime(reached),
        })

warnings_df = pd.DataFrame(warning_rows)
warnings_df["hours_of_warning"] = ((warnings_df["river_reached_it"] - warnings_df["first_warning"])
                                   .dt.total_seconds() / 3600).round(1)
print(warnings_df.to_string(index=False))
```

**Output:**

```
        category         model       first_warning    river_reached_it  hours_of_warning
   flood (12 ft)    river_only 2016-09-25 12:00:00 2016-09-25 18:30:00               6.5
   flood (12 ft) with_upstream 2016-09-24 00:00:00 2016-09-25 18:30:00              42.5
moderate (14 ft)    river_only 2016-09-25 18:00:00 2016-09-25 23:00:00               5.0
moderate (14 ft) with_upstream 2016-09-24 06:00:00 2016-09-25 23:00:00              41.0
   major (16 ft)    river_only 2016-09-26 00:00:00 2016-09-26 03:45:00               3.8
   major (16 ft) with_upstream 2016-09-24 12:00:00 2016-09-26 03:45:00              39.8
```

As you can see, the upstream gauges give a much earlier warning. The river-only model first forecast major flooding at 00:00 UTC on September 26. This was only `3.8` hours before the river reached 16 feet at 03:45. The upstream model forecast major flooding at 12:00 UTC on September 24, `39.8` hours in advance. The other two categories show the same pattern. The upstream model gave `42.5` hours of warning for flood stage and `41.0` hours for moderate flooding. The river-only model gave only `6.5` and `5.0` hours.

## Writing a Flood-Risk Report with Claude

Forecast tables are hard to read quickly. In this section, you will see how to use Claude to turn the latest gauge readings and a forecast into a short flood-risk report. An emergency management team can use this report to plan its response.

The `flood_report()` function in the script below collects the data that was available at the issue time. This includes the latest hourly level of each gauge, the change over the last 24 hours, the current flood category of each gauge, and the crest travel times from the August flood. We calculate the flood category in code, so the model does not need to compare each level with four thresholds. The function then retrieves the upstream model's forecast for the issue time from GridDB. Finally, it sends both tables to Claude, along with a system prompt that describes the structure of the report.

The model here is Claude Sonnet 4.6, but any other Anthropic model will also work.

```python
client = anthropic.Anthropic()

REPORT_PROMPT = """You are a hydrologist who writes flood-risk reports for the emergency management team of
Cedar Rapids, Iowa. You receive the latest readings from the river gauges on the Cedar River and a 48-hour
forecast of the river level at Cedar Rapids made with the Chronos-2 model.

Write a short report with four parts: Current Situation, Forecast, Flood Risk, and Recommended Actions.
Use only the numbers you are given, give all times in UTC, and describe the uncertainty with the 10th and
90th percentile levels. Base the recommended actions on the forecast levels and timing, and do not invent
local details such as street names or elevations. Keep the report under 300 words."""

def flood_report(issue_time):
    issue_time = pd.Timestamp(issue_time)
    now = hourly.set_index("ts").loc[issue_time]
    day_ago = hourly.set_index("ts").loc[issue_time - pd.Timedelta(hours=24)]
    travel = crests[crests["event"] == "August"].set_index("gauge")["hours_to_cedar_rapids"]

    latest = gauges[["gauge", "action_ft", "flood_ft", "moderate_ft", "major_ft"]].copy()
    latest["level_ft"] = latest["gauge"].map(now).round(2)
    latest["change_24h_ft"] = (latest["gauge"].map(now) - latest["gauge"].map(day_ago)).round(2)
    latest["category"] = "below action"
    for name in ["action", "flood", "moderate", "major"]:
        latest.loc[latest["level_ft"] >= latest[f"{name}_ft"], "category"] = name
    latest["hours_to_cedar_rapids_aug_2016"] = latest["gauge"].map(travel)

    outlook = sql_df(f"""
        SELECT valid_time, ROUND(q10, 2) AS q10, ROUND(q50, 2) AS q50, ROUND(q90, 2) AS q90
        FROM river_forecasts
        WHERE model = 'with_upstream' AND issue_time = TIMESTAMP('{issue_time:%Y-%m-%dT%H:%M:%S}Z')
        ORDER BY valid_time
    """)

    message = f"""Forecast issued at {issue_time:%Y-%m-%d %H:%M} UTC.

Gauges from upstream to downstream (levels in feet; hours_to_cedar_rapids is how long the
crest of the August 2016 rise took to reach Cedar Rapids):
{latest.to_string(index=False)}

Cedar Rapids flood stages: action 10 ft, flood 12 ft, moderate 14 ft, major 16 ft.

Forecast for Cedar Rapids every 3 hours (q50 is the median, q10 and q90 the 10th and 90th percentiles):
{outlook.iloc[2::3].to_string(index=False)}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        system=REPORT_PROMPT,
        messages=[{"role": "user", "content": message}]
    )
    return response.content[0].text

report = flood_report(ISSUE_TIME)
print(report)
```

**Output:**

<img src="images\img3-flood-risk-report.png">

The above output shows the report generated by Claude. The report explains that the river at Cedar Rapids is at `9.66` feet, below action stage. Meanwhile, the Waterloo gauge has risen `10.22` feet in the last 24 hours to `22.41` feet, which is above its major flood stage. Based on the forecast, the report expects Cedar Rapids to reach flood stage around 12:00 UTC on September 25. It expects moderate flood stage around 21:00 and major flood stage around 06:00 UTC on September 26. At the end of the forecast window, the forecast range is `13.03` to `25.13` feet.

We can compare the report with what actually happened. The river reached flood stage at 18:30 UTC on September 25, six and a half hours after the median forecast. It reached moderate flood stage at 23:00 and major flood stage at 03:45 UTC on September 26, about two hours earlier than the report says. The report also makes one wrong estimate. It uses the `58`-hour travel time from the August flood to estimate when the Waterloo crest will reach Cedar Rapids. However, the Waterloo crest was still nine hours away, and the September flood moved more slowly. As a result, the river at Cedar Rapids crested at 15:30 UTC on September 27, about 75 hours after the report was issued.

## Asking Claude About the Forecasts

The report uses a single forecast and only the data available at that time. Since all 58 forecasts and the actual levels are stored in GridDB, we can also look back at the whole flood and compare the two models. In this section, you will see how to retrieve the forecasts from GridDB with SQL and summarize them. You will also create a chatbot that answers questions about the forecasts.

### Building a Summary of the Forecasts

There are 2,784 forecast rows. Pasting all of them into a prompt would cost many tokens and make Claude's answers less focused, so we send a compact Pandas summary instead. The script below retrieves the forecasts with SQL. It builds the summary from the forecasts and from the tables we created earlier.

```python
log = sql_df("SELECT * FROM river_forecasts ORDER BY issue_time, model, lead_hours")
for col in ["issue_time", "valid_time"]:
    log[col] = pd.to_datetime(log[col])

def build_summary(log):
    parts = []
    parts.append(f"Forecasts: {log['issue_time'].nunique()} issue times every 6 hours from "
                 f"{log['issue_time'].min():%Y-%m-%d %H:%M} to {log['issue_time'].max():%Y-%m-%d %H:%M} UTC, "
                 f"each {log['lead_hours'].max()} hours ahead, for the Cedar River at Cedar Rapids, Iowa")
    parts.append("Models: river_only uses only the Cedar Rapids gauge; with_upstream also uses the Austin, "
                 "Charles City, Janesville and Waterloo gauges, each shifted by 48 hours")
    parts.append("Cedar Rapids flood stages: action 10 ft, flood 12 ft, moderate 14 ft, major 16 ft. All times are UTC.")

    # Crests along the river in the two floods
    table = crests.pivot(index="gauge", columns="event", values=["crest_ft", "crest_time", "hours_to_cedar_rapids"])
    table.columns = [f"{event}_{value}" for value, event in table.columns]
    table = table.loc[list(GAUGES)].join(gauges.set_index("gauge")[["flood_ft", "major_ft"]])
    parts.append(f"\n--- Crests at Each Gauge (upstream to downstream) ---\n{table.to_string()}")

    # Accuracy
    parts.append(f"\n--- Accuracy by Model (feet) ---\n{scores.to_string(index=False)}")
    lead = by_lead.pivot(index="lead_time", columns="model", values="mean_abs_error_ft")
    parts.append(f"\n--- Mean Absolute Error by Lead Time (feet) ---\n{lead.to_string()}")

    # Highest level each forecast expected within its 48 hours
    crest_fc = log.pivot_table(index="issue_time", columns="model", values="q50", aggfunc="max").round(2)
    crest_fc["observed_max"] = log.groupby("issue_time")["observed"].max().round(2)
    crest_fc.index = crest_fc.index.strftime("%m-%d %H:%M")
    parts.append(f"\n--- Highest Forecast Level (median) vs Highest Observed Level in Each 48-Hour Window ---\n{crest_fc.to_string()}")

    # Warning times
    parts.append(f"\n--- First Forecast Showing Each Flood Category ---\n{warnings_df.to_string(index=False)}")
    extra = warnings_df.pivot(index="category", columns="model", values="hours_of_warning")
    extra["extra_hours_with_upstream"] = extra["with_upstream"] - extra["river_only"]
    parts.append(f"\n--- Extra Warning from the Upstream Gauges (hours) ---\n{extra.to_string()}")

    # Observed levels
    obs = observed["2016-09-21":"2016-10-03"].iloc[::6].round(2)
    obs.index = obs.index.strftime("%m-%d %H:%M")
    parts.append(f"\n--- Observed Level at Cedar Rapids Every 6 Hours (ft) ---\n{obs.to_string()}")

    return "\n".join(parts)

data_summary = build_summary(log)
print(data_summary[:600])
```

**Output:**

```
Forecasts: 29 issue times every 6 hours from 2016-09-22 00:00 to 2016-09-29 00:00 UTC, each 48 hours ahead, for the Cedar River at Cedar Rapids, Iowa
Models: river_only uses only the Cedar Rapids gauge; with_upstream also uses the Austin, Charles City, Janesville and Waterloo gauges, each shifted by 48 hours
Cedar Rapids flood stages: action 10 ft, flood 12 ft, moderate 14 ft, major 16 ft. All times are UTC.

--- Crests at Each Gauge (upstream to downstream) ---
             August_crest_ft September_crest_ft   August_crest_time September_crest_time August_hours_to_cedar_rapids September_hours
```

The `build_summary()` function divides the forecasts into eight blocks:

- **Overview.** The number of issue times, how far ahead each forecast looks, the gauges each model uses, and the flood stages at Cedar Rapids.
- **Crests at each gauge.** The height and time of both crests at every gauge, with the travel time to Cedar Rapids and the flood and major stages.
- **Accuracy by model.** The mean absolute error and the share of hours inside the 80% range.
- **Mean absolute error by lead time.** The same error in 12-hour blocks of lead time.
- **Highest forecast level in each window.** For every issue time, the highest median level each model expected and the highest level the river reached.
- **First forecast showing each flood category.** When each model first forecast each category, and how much warning that gave.
- **Extra warning from the upstream gauges.** How many more hours of warning the upstream model gave for each category.
- **Observed level at Cedar Rapids.** The level every 6 hours from September 21 to October 3.

Together, these eight blocks cover all 58 forecasts in a fraction of the tokens the raw rows would take.

### Creating the Forecast Chatbot

Next, we create the chatbot. Its system prompt includes the full summary and asks Claude to support each claim with numbers from it. The `FloodForecastChatbot` class stores every question and answer in a history list, so Claude can refer back to earlier answers when we ask a follow-up.

```python
SYSTEM_PROMPT = f"""You are a flood forecasting analyst for the Cedar River in Iowa. During the September 2016
flood, a Chronos-2 model forecast the river level at Cedar Rapids every 6 hours, 48 hours ahead, once with the
Cedar Rapids gauge alone and once with four upstream gauges added. You have a summary of those forecasts and of
what the river did.

Always ground your answers in the specific numbers from the summary below. Keep your answers short and practical.

DATA:
{data_summary}
"""


class FloodForecastChatbot:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.history = []

    def ask(self, question):
        self.history.append({"role": "user", "content": question})
        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=self.history
        )
        answer = response.content[0].text
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def reset(self):
        self.history = []
        print("History cleared.")


chatbot = FloodForecastChatbot()
print("Chatbot ready!")
```

**Output:**

```
Chatbot ready!
```

The chatbot is now ready for our questions about the forecasts.

### Ask Questions

We will ask three questions. The first is about how the crest forecasts changed as the flood got closer. The second compares how much warning each model gave. The third builds on the second and asks how far ahead the forecasts can be trusted.

#### Question 1: How the Crest Forecasts Changed

```python
# Q1: How the crest forecasts changed as the flood came down the river
print(chatbot.ask("How did the crest forecasts of the two models change from September 22 to September 29, "
                  "and how did they compare with what the river actually did?"))
```

**Output (partial screenshot):**

<img src="images\img4-crest-forecasts-partial-output.png">

In its answer, Claude divides the week into stages, and its description matches Chart 4 below. On September 22 and 23, both models expected a crest between `9.2` and `9.7` feet. This was close to the actual river level during those two days. Over the next day, the crest forecast of the upstream model increased to `13.4`, `15.4`, and `17.5` feet. In the same period, the river-only forecast stayed between `9.4` and `9.9` feet. Claude also points out that both models overestimated the actual crest of `21.97` feet on September 26, when the river was rising fastest. On that day, their forecasts went up to 25 feet. After the crest, both forecasts stayed within about a foot of the highest observed level.

#### Question 2: How Much Warning Each Model Gave

```python
# Q2: How much warning each model gave before each flood category
print(chatbot.ask("How much warning did each model give before Cedar Rapids reached flood stage, "
                  "moderate flood stage, and major flood stage?"))
```

**Output (partial screenshot):**

<img src="images\img5-warning-times-partial-output.png">

Claude takes the warning times directly from the summary. The upstream gauges added `36` hours of warning to each flood category. The warning time increased from `6.5`, `5.0`, and `3.8` hours to `42.5`, `41.0`, and `39.8` hours. Claude also notes that less than four hours of warning before major flooding is barely enough time to issue public alerts.

However, two statements in the last paragraph are not correct. First, the difference is exactly 36 hours for all three categories because of our forecast schedule. We issued a forecast every 6 hours, and each model forecast the next category one forecast later. The number does not come from the speed of the flood. Second, the `66`-hour travel time from Waterloo is longer than the 48-hour window, not within it. This is why the Waterloo reading from 48 hours earlier still describes water that has not reached Cedar Rapids yet.

#### Question 3: How Far Ahead the Forecasts Can Be Trusted

```python
# Q3: Follow-up that builds on the warning times from Question 2
print(chatbot.ask("Following up on those warning times: how accurate was each model 37 to 48 hours ahead, "
                  "and how much of the extra warning from the upstream gauges can the city rely on?"))
```

**Output (partial screenshot):**

<img src="images\img6-long-range-accuracy-partial-output.png">

Claude still has the previous answer in its history, so it takes the 36-hour head start from it and compares it with the error table. For lead times of 37 to 48 hours, the mean error of the upstream model is `1.22` feet. The error of the river-only model is `3.34` feet. Claude concludes that most of the extra warning time can be used to prepare crews and issue flood watches. However, the exact crest level is still uncertain by one to two feet that far ahead.

Two of Claude's statements need a correction. The `91%` figure covers all lead times, not only 37 to 48 hours. Also, an 80% range that contains the actual level 91% of the time is wider than it needs to be. Therefore, the upstream model is not exactly well-calibrated. For flood planning, however, a range that is too wide is safer than a range that is too narrow.

## Visualizing the Forecasts

Claude can also write plotting code for us. In the script below, `generate_and_run_chart()` receives a DataFrame queried from GridDB along with a short description of the chart. It passes both to Claude, strips any markdown fences from the reply, and executes the code that comes back.

````python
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
- cartopy is installed and may be used for maps
- Use a figure size around (10, 6) unless the request asks for another size
- Always include plt.tight_layout() and plt.show()
- Add a clear title and axis labels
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
    # We save and show the figure ourselves, so we drop any plt.show() in the code.
    code = re.sub(r'^\s*plt\.show\(\)\s*$', '', code, flags=re.MULTILINE)

    globals()["chart_df"] = df
    exec(code, globals())
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.show()
````

The function uses a shared `client` and a `chart_history` list defined outside it. The first call includes the chart rules together with the data. Later calls send just the new data and request, and each question and reply is appended to `chart_history`. With this memory, a later request can simply ask for "the same colors", and Claude knows which colors we mean.

The reply is plain matplotlib code. We execute it with `exec(code, globals())`, which gives it access to `chart_df`, `plt`, `pd`, and `np`. The function then saves the chart in the `images` folder. The request is only a sentence of English, so the charts can go well beyond simple bars. The first chart, for example, is a map drawn with cartopy.

#### Chart 1: The Gauges Along the Cedar River

```python
# Chart 1: the seven gauges, colored by how far the September crest went above flood stage
gauge_map = sql_df("SELECT gauge, name, latitude, longitude, flood_ft FROM river_gauges")
september = crests[crests["event"] == "September"].set_index("gauge")["crest_ft"]
gauge_map["crest_ft"] = gauge_map["gauge"].map(september)
gauge_map["feet_above_flood"] = (gauge_map["crest_ft"] - gauge_map["flood_ft"]).round(2)

generate_and_run_chart(
    gauge_map,
    "a map titled Cedar River Gauges and Their September 2016 Crests, drawn with cartopy on a light basemap: "
    "light-blue water, light-beige land, gray US state borders, and the rivers from the Natural Earth 10m "
    "rivers_lake_centerlines feature as thin blue lines. Zoom to the gauges with a margin of about one degree, "
    "write Minnesota and Iowa inside the map near its left edge, above and below the state border, and color "
    "each gauge by feet_above_flood with a light-to-dark red scale from 0 to 10 and a colorbar. Label each gauge "
    "with its town and crest_ft using ax.annotate with textcoords offset points: put the labels for Charles "
    "City, Waterloo and Vinton on the left of their markers and the others on the right, and nudge the Palo "
    "label up and the Cedar Rapids label down so they do not touch",
    save_path="images/img7-cedar-river-gauge-map.png",
)
```

**Output:**

<img src="images\img7-cedar-river-gauge-map.png">

The above map shows the seven gauges along the Cedar River, from Austin, just north of the Iowa border, to Cedar Rapids. All seven gauges went above flood stage in September. Waterloo and Cedar Rapids have the darkest markers, with crests `9.95` and `9.97` feet above flood stage. Janesville has the lightest marker, with a crest `3.27` feet above flood stage.

#### Chart 2: The Flood Moving Downstream

For the second chart, we call the `hourly_levels()` function with `hours=3`. GridDB then returns one level every three hours for the two weeks of the flood. We subtract the flood stage of each gauge from its levels. This puts all seven gauges on the same scale, where a value above zero means the river is above flood stage at that gauge.

```python
# Chart 2: level above or below flood stage at each gauge, every 3 hours
wave = None
for gauge in GAUGES:
    levels = hourly_levels(gauge, "2016-09-19T00:00:00Z", "2016-10-05T00:00:00Z", hours=3)
    wave = levels if wave is None else wave.merge(levels, on="ts")
wave["ts"] = pd.to_datetime(wave["ts"]).dt.strftime("%Y-%m-%d %H:%M")

flood_stage = gauges.set_index("gauge")["flood_ft"]
for gauge in GAUGES:
    wave[gauge] = (wave[gauge] - flood_stage[gauge]).round(2)

generate_and_run_chart(
    wave,
    "small multiples titled The September 2016 Flood Moving Down the Cedar River, with one panel per gauge, "
    "stacked from austin at the top to cedar_rapids at the bottom and sharing the x axis. Each value is the level "
    "in feet above (positive) or below (negative) that gauge's flood stage. Write the gauge name inside each "
    "panel, use ft as the y label of each panel, draw each line in #2a78d6, shade the area above zero, draw a "
    "gray line at zero, mark the crest in each panel with a dot labeled with its time in UTC (like Sep 23 "
    "06:00), and use a tall figure of about (10, 12)",
    save_path="images/img8-flood-wave.png",
)
```

**Output:**

<img src="images\img8-flood-wave.png">

The above chart shows how the flood moved down the river. Based on the three-hour averages, the river crested at Austin at 06:00 UTC on September 23. It crested at Charles City and Janesville at 03:00 on September 24 and at Waterloo at 21:00 on the same day. It then crested at Vinton at 12:00 on September 26, at Palo at 06:00 on September 27, and at Cedar Rapids at 12:00 on September 27. That is more than four days after Austin. You can also see that the river stayed above flood stage longer at the downstream gauges. At Cedar Rapids, the river was above flood stage from 18:30 UTC on September 25 to 10:30 UTC on October 2, almost seven days. In contrast, the September flooding at Austin lasted less than three days.

#### Chart 3: Two Forecasts from the Morning of September 24

```python
# Chart 3: the two forecasts issued at 12:00 UTC on September 24, with the observed level
issued = sql_df(f"""
    SELECT valid_time, model, q10, q50, q90
    FROM river_forecasts
    WHERE issue_time = TIMESTAMP('{ISSUE_TIME:%Y-%m-%dT%H:%M:%S}Z')
""")
issued = issued.pivot(index="valid_time", columns="model", values=["q10", "q50", "q90"])
issued.columns = [f"{model}_{q}" for q, model in issued.columns]
issued.index = pd.to_datetime(issued.index)

window = observed[ISSUE_TIME - pd.Timedelta(hours=72):ISSUE_TIME + pd.Timedelta(hours=HORIZON)]
two_forecasts = window.rename("observed").to_frame().join(issued).round(2)
two_forecasts = two_forecasts.reset_index().rename(columns={"ts": "time"})
two_forecasts["time"] = two_forecasts["time"].dt.strftime("%Y-%m-%d %H:%M")

generate_and_run_chart(
    two_forecasts,
    "a chart titled Two Forecasts Issued at 12:00 UTC on September 24, 2016, with the observed level at Cedar "
    "Rapids as a dark gray line, and the two forecasts as median lines with shaded "
    "bands from q10 to q90: river_only in #eb6834 and with_upstream in #2a78d6. Add a dotted vertical line at the "
    "forecast time 2016-09-24 12:00, and thin gray dashed horizontal lines labeled flood stage 12 ft, moderate "
    "14 ft and major 16 ft",
    save_path="images/img9-two-forecasts.png",
)
```

**Output:**

<img src="images\img9-two-forecasts.png">

This chart puts the two forecasts we made earlier side by side. The orange range of the river-only forecast stays close to 10 feet for the whole forecast window. The blue range of the upstream forecast widens, and its median line crosses all three flood stage lines. The actual level, shown as a dark gray line, starts rising on September 25. It stays within the blue range for `46` of the `48` forecast hours, compared with `18` hours for the orange range. At the end of the forecast window, the actual level is `18.98` feet, slightly above the blue median of `17.54` feet.

#### Chart 4: Crest Forecasts Through the Flood

Since the chart function keeps its history, the request for this chart can be short. Claude reuses the colors and the flood stage lines from Chart 3.

```python
# Chart 4: the highest level each forecast expected within its 48 hours, by forecast time
crest_by_issue = sql_df("""
    SELECT issue_time, model, ROUND(MAX(q50), 2) AS forecast_crest, ROUND(MAX(observed), 2) AS observed_crest
    FROM river_forecasts
    GROUP BY issue_time, model
    ORDER BY issue_time
""")
crest_by_issue["issue_time"] = pd.to_datetime(crest_by_issue["issue_time"]).dt.strftime("%m-%d %H:%M")

generate_and_run_chart(
    crest_by_issue,
    "now a line chart titled Highest Level Each Forecast Expected, with forecast_crest by issue_time for the "
    "two models in the same colors, observed_crest as a dark gray line labeled Highest observed level in the "
    "next 48 hours, and the same flood stage lines",
    save_path="images/img10-crest-forecast-by-issue-time.png",
)
```

**Output:**

<img src="images\img10-crest-forecast-by-issue-time.png">

Each point in the above chart shows the highest level a forecast expected within its 48 hours. All forecasts issued before 18:00 UTC on September 23 expected the river to stay below the 10-foot action stage. This means neither model gave a false alarm before the flood. After that, the blue line of the upstream model rises about a day and a half before the orange line of the river-only model. The orange line only rises when the water reaches Cedar Rapids. Both lines go above the actual crest on September 26, as Claude mentioned in its first answer. They then stay about a foot below the observed level as the river goes down.

#### Chart 5: Forecast Error by Lead Time

```python
# Chart 5: mean absolute error for every lead time from 1 to 48 hours
error_by_lead = sql_df("""
    SELECT lead_hours, model, ROUND(AVG(ABS(q50 - observed)), 2) AS mean_abs_error_ft
    FROM river_forecasts
    GROUP BY lead_hours, model
    ORDER BY lead_hours
""")

generate_and_run_chart(
    error_by_lead,
    "a line chart titled Forecast Error by Lead Time, with mean_abs_error_ft against lead_hours for the two "
    "models in the same colors",
    save_path="images/img11-error-by-lead-time.png",
)
```

**Output:**

<img src="images\img11-error-by-lead-time.png">

Both models have an error of about `0.4` feet for a forecast one hour ahead, and the error of both models increases with the lead time. However, the error of the river-only model increases much faster. At 24 hours, the river-only error is `1.70` feet, compared with `0.82` feet for the upstream model. At 48 hours, the river-only error reaches `3.78` feet, while the upstream error is only `1.38` feet. The longer the lead time, the more of the water that will reach Cedar Rapids is still upstream. Only the upstream model uses those readings.

## Conclusion

In this article, we built a river flood forecasting workflow with Amazon's Chronos-2 model, Anthropic's Claude API, and GridDB Cloud. We stored six months of 15-minute readings from seven Cedar River gauges in GridDB time series containers. We converted the readings to hourly levels with a `GROUP BY RANGE` query and used Chronos-2 to forecast the water level at Cedar Rapids 48 hours ahead. Adding four upstream gauges, shifted by 48 hours, increased the warning time before major flooding from less than four hours to more than a day and a half. Finally, we stored the forecasts in GridDB, evaluated them with SQL, and used Claude to write a flood-risk report, answer questions, and create charts.

You can extend this approach by retrieving new readings from the USGS API every 15 minutes and making a new forecast after each update. You can also add rainfall forecasts as another known future covariate, or forecast the water level at other gauges, such as Waterloo or Vinton. Since the readings, the forecasts, and their scores are all stored in GridDB, you can compare each new forecast with the actual river level as soon as the next readings arrive.

The complete notebook for this article is in the [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Flood%20Forecasting%20with%20Claude%20and%20GridDB). For questions about GridDB, ask on Stack Overflow and tag your question with `griddb`, and our engineers will be glad to help with forecasting or any other use case.
