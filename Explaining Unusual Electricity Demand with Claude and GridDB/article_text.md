The electricity demand of Great Britain follows a steady rhythm. It is higher on weekdays than at weekends, higher in winter than in summer, and the same weekday usually looks much like the week before. Some days break this rhythm by more than ten percent. A cold snap, a heatwave, a bank holiday or a storm can push demand far away from its usual level. Finding these days in the data is easy with SQL, but the data cannot tell you why a day was different. For that, someone has to read the weather reports and the news of that day. [Claude](https://platform.claude.com/docs/en/models/overview) can do this reading for you with its [web search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool), and [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) can keep both the half-hourly demand data and Claude's explanations.

In this article, we will find the twelve most unusual days of 2026 in the electricity demand of Great Britain and ask Claude, the AI model from [Anthropic](https://www.anthropic.com/), to explain each of them. You will download the half-hourly demand data from the [National Energy System Operator](https://www.neso.energy/) (NESO), store it in a GridDB Cloud time series container and calculate the daily demand with SQL. We then compare every day with the same weekday in the surrounding weeks, pick the days that differ most, and send them to Claude with web search turned on. Claude returns the cause, a short explanation and the web pages it used, and we store these answers in GridDB as well. Finally, we check the answers against the official list of bank holidays and draw three charts of the results.


**Prerequisites**:
To follow along, you need:

* Your own GridDB Cloud instance. It is sold through the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo), where the free tier is big enough for this tutorial. The [sign-up post](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) covers the purchase on Azure, while the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) lists the steps for creating a user and allowing your IP address.
* An Anthropic API key from the [Claude Console](https://platform.claude.com/). Web search is turned on for every organization unless an administrator has switched it off, and each search costs one cent on top of the normal token price.
* Java, and the jar files of the GridDB JDBC driver, which the GridDB Cloud dashboard offers as a download. All SQL queries in this article run through this driver.

Writing the rows uses the GridDB Web API, and reading them back uses SQL over JDBC.

Note: The notebook and the data of this article are in my [GitHub repository of GridDB articles](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Explaining%20Unusual%20Electricity%20Demand%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

We need four libraries besides the usual pandas, NumPy and Matplotlib. The `anthropic` library sends the requests to Claude, `python-dotenv` reads the credentials from a `.env` file, and `JPype1` together with `jaydebeapi` opens the JDBC connection to GridDB.

```
!pip install -q python-dotenv
!pip install -q anthropic
!pip install -q JPype1
!pip install -q jaydebeapi
```

The script below imports everything we use in this article and loads the `.env` file.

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

import jpype
import jaydebeapi
import anthropic

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Downloading the Demand Data from NESO

NESO runs the electricity system of Great Britain and publishes the national demand for every half hour on its [data portal](https://www.neso.energy/data-portal/historic-demand-data), with one CSV file per year. The data comes under the NESO Open Data Licence, which asks you to include the statement "Supported by National Energy SO Open Data" when you use it. NESO adds new days about three weeks after they happen. The script below asks the portal's API for the links of the 2025 and 2026 files, reads both into one DataFrame and shows the first rows of the columns we need.

```python
# The NESO data portal lists one file per year. We ask its API for the links of 2025 and 2026.
package = requests.get("https://api.neso.energy/api/3/action/package_show?id=historic-demand-data").json()
links = {r["name"][-4:]: r["url"] for r in package["result"]["resources"] if r["name"][-4:] in ("2025", "2026")}

raw = pd.concat([pd.read_csv(links[year]) for year in ("2025", "2026")], ignore_index=True)
print(raw.shape)
print("First day:", raw["SETTLEMENT_DATE"].iloc[0], "| Last day:", raw["SETTLEMENT_DATE"].iloc[-1])
raw[["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND", "TSD", "EMBEDDED_SOLAR_GENERATION", "EMBEDDED_WIND_GENERATION"]].head()
```

**Output:**

<img src="images\img1-neso-demand-data.png">

The two files hold `33,456` half-hourly rows in `23` columns, from January 1, 2025 to November 28, 2026. NESO keeps extending and correcting these files, so the GitHub folder of this article also contains both files as we downloaded them on December 19, 2026. We use six of the columns:

* `SETTLEMENT_DATE` and `SETTLEMENT_PERIOD`: the day and the half hour of the day. Period `1` runs from 00:00 to 00:30 UK time, period `2` from 00:30 to 01:00, and so on.
* `ND` (national demand): the electricity in megawatts (MW) that the power stations on the national transmission network produce for the country's demand. It does not include the electricity that power stations use themselves, pumped storage pumping or exports to other countries.
* `TSD` (transmission system demand): `ND` plus those three items. We do not use it further.
* `EMBEDDED_SOLAR_GENERATION` and `EMBEDDED_WIND_GENERATION`: NESO's estimates of the electricity from solar panels and smaller wind farms that are connected to local networks instead of the transmission network.

The last two columns matter for our question. Electricity from rooftop solar panels never reaches the transmission network, so on a sunny day `ND` drops even if people use the same amount of electricity as on a cloudy day. To measure how much electricity people actually used, we add the embedded solar and wind estimates to `ND` and call the result the total demand.

A settlement period only says which half hour of the day a row belongs to. The next script turns the date and the period into a UTC timestamp, which we can use as the row key in GridDB. On the day the clocks go forward, a UK day has only 46 half hours, and on the day they go back it has 50. Counting the half hours from midnight UK time, written in UTC, gives every row a unique time in the right order on these days too.

```python
demand = pd.DataFrame({
    "settlement_date": pd.to_datetime(raw["SETTLEMENT_DATE"]),
    "settlement_period": raw["SETTLEMENT_PERIOD"].astype("int64"),
    "national_demand_mw": raw["ND"].astype("int64"),
    "embedded_solar_mw": raw["EMBEDDED_SOLAR_GENERATION"].astype("int64"),
    "embedded_wind_mw": raw["EMBEDDED_WIND_GENERATION"].astype("int64"),
})

# Period 1 starts at midnight UK time. Counting half hours from that midnight in UTC keeps
# the 46 periods of the March clock change and the 50 periods of the October one in order.
uk_midnight = (demand["settlement_date"].dt.tz_localize("Europe/London")
               .dt.tz_convert("UTC").dt.tz_localize(None))
demand.insert(0, "period_start", uk_midnight + pd.to_timedelta((demand["settlement_period"] - 1) * 30, unit="min"))

periods_per_day = demand.groupby("settlement_date").size()
print("Unique period start times:", demand["period_start"].is_unique)
print("Days by number of periods:", periods_per_day.value_counts().to_dict())
print("Clock change days:", [d.strftime("%Y-%m-%d") for d in periods_per_day[periods_per_day != 48].index])
```

**Output:**

```
Unique period start times: True
Days by number of periods: {48: 693, 46: 2, 50: 2}
Clock change days: ['2025-03-30', '2025-10-26', '2026-03-29', '2026-10-25']
```

All `33,456` period start times are unique. `693` days have the normal 48 periods, and the four clock change days of 2025 and 2026 have `46` or `50`.


## Storing the Demand Data in GridDB

This section creates the containers and uploads the half-hourly rows over the Web API.

### Creating a GridDB Connection

The following script reads the Web API address, the username and the password from the `.env` file, builds the request `headers` and calls the `checkConnection` endpoint.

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

GridDB answers with `200`, so the credentials work. A `403` here usually means that the portal does not know your IP address yet, and you can add it on the WEBAPI ACCESS tab.

### Creating the Containers

We create two containers. `uk_demand` is a time series container for the half-hourly rows, and its row key is the UTC start time of each period. We also keep the UK date and the period number as columns, because the days we analyze are UK days. `demand_explanations` is a collection with one row per unusual day. Its row key is the date, and Claude's answers will go into its last columns.

```python
containers = {
    # Half-hourly demand. The UTC start time of each period is the row key of this time series container.
    "uk_demand": ("TIME_SERIES", True, [
        {"name": "period_start", "type": "TIMESTAMP"},
        {"name": "settlement_date", "type": "TIMESTAMP"},
        {"name": "settlement_period", "type": "LONG"},
        {"name": "national_demand_mw", "type": "LONG"},
        {"name": "embedded_solar_mw", "type": "LONG"},
        {"name": "embedded_wind_mw", "type": "LONG"},
    ]),
    # One row per unusual day, filled with Claude's explanation later.
    "demand_explanations": ("COLLECTION", True, [
        {"name": "settlement_date", "type": "TIMESTAMP"},
        {"name": "total_demand_mw", "type": "DOUBLE"},
        {"name": "expected_mw", "type": "DOUBLE"},
        {"name": "difference_pct", "type": "DOUBLE"},
        {"name": "bank_holiday", "type": "STRING"},
        {"name": "cause", "type": "STRING"},
        {"name": "explanation", "type": "STRING"},
        {"name": "sources", "type": "STRING"},
        {"name": "web_searches", "type": "LONG"},
        {"name": "input_tokens", "type": "LONG"},
        {"name": "output_tokens", "type": "LONG"},
    ]),
}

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
uk_demand (TIME_SERIES) - Status Code: 201
demand_explanations (COLLECTION) - Status Code: 201
```

Both containers return `201`, which means GridDB created them.

### Inserting the Half-Hourly Data

GridDB reads timestamps as ISO 8601 strings that end in `Z`, and `to_griddb_time` writes them in that form. `format_row` turns NumPy numbers into plain Python values and missing values into `None`, and `insert_rows` sends the rows in requests of 10,000.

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

upload = demand.copy()
upload["period_start"] = to_griddb_time(upload["period_start"])
upload["settlement_date"] = to_griddb_time(upload["settlement_date"])
insert_rows("uk_demand", upload)
```

**Output:**

```
uk_demand: inserted 33456 / 33456 rows
```

GridDB counted `33,456` new rows in `uk_demand`, the same number as in our DataFrame.


## Finding the Unusual Days

From here on, every query goes to GridDB over JDBC. We first add up the half hours into days with SQL, then work out what each day's demand should have been, and finally choose the days that differ most.

### Opening the JDBC Connection

JDBC needs three items from the cloud dashboard of GridDB. The Support page offers a library bundle, and the jars in its `JDBC` folder belong in a folder called `jars` beside the notebook. The Overview page of your cluster shows a notification provider URL, which goes into `.env` under the name `azure_provider_url`. Last, JDBC has its own IP allowlist on the GRIDDB ACCESS tab, apart from the Web API list. This [GridDB post about local connections](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) walks through each step with screenshots.

In the next script, JPype launches a Java virtual machine with these jars, `jaydebeapi` opens the connection, and the helper `sql_df` gives back the rows of a query as a DataFrame with named columns. The first query groups the rows by UK date and averages the total demand, the national demand and the two embedded sources for every day.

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

daily = sql_df("""
    SELECT settlement_date,
           COUNT(*) AS periods,
           ROUND(AVG(national_demand_mw + embedded_solar_mw + embedded_wind_mw), 0) AS total_demand_mw,
           ROUND(AVG(national_demand_mw), 0) AS national_demand_mw,
           ROUND(AVG(embedded_solar_mw), 0) AS solar_mw,
           ROUND(AVG(embedded_wind_mw), 0) AS wind_mw
    FROM uk_demand
    GROUP BY settlement_date
    ORDER BY settlement_date
""")
daily["settlement_date"] = pd.to_datetime(daily["settlement_date"])
print(daily.shape)
print(daily.head().to_string(index=False))
```

**Output:**

```
(697, 6)
settlement_date  periods  total_demand_mw  national_demand_mw  solar_mw  wind_mw
     2025-01-01       48          29123.0             25428.0      86.0   3609.0
     2025-01-02       48          34281.0             31568.0    1040.0   1673.0
     2025-01-03       48          35988.0             33568.0     977.0   1444.0
     2025-01-04       48          33642.0             32383.0     237.0   1021.0
     2025-01-05       48          33288.0             30737.0      93.0   2457.0
```

We have `697` days, with all values in megawatts. January 1, 2025 shows what a holiday does: its total demand of `29,123` MW is `5,158` MW lower than on January 2, when it was `34,281` MW. You can also see that the embedded sources are not small. On January 1, the wind farms on local networks produced `3,609` MW on average, which is energy that `ND` alone would not show.

### Calculating the Expected Demand

To call a day unusual, we need to know what its demand normally would be. We use a simple rule: the expected demand of a day is the median of the same weekday one, two and three weeks before and after. For a Monday, that means the six Mondays around it. The median ignores one odd Monday among the six, and looking both backward and forward follows the slow change of the seasons.

Bank holidays would spoil this rule, because a holiday Monday looks more like a Sunday. The script downloads the official list of bank holidays for England and Wales from [GOV.UK](https://www.gov.uk/bank-holidays) and leaves these days, and the days from Christmas Eve to New Year's Day, out of the comparison. A day needs at least three comparison days to get an expected value.

```python
holidays = requests.get("https://www.gov.uk/bank-holidays.json").json()["england-and-wales"]["events"]
bank_holidays = {pd.Timestamp(h["date"]): h["title"] for h in holidays}

def is_special(day):
    # Bank holidays and the days from Christmas Eve to New Year's Day are not normal days.
    return day in bank_holidays or (day.month == 12 and day.day >= 24) or (day.month == 1 and day.day == 1)

totals = daily.set_index("settlement_date")["total_demand_mw"]

def expected_demand(day):
    # The median of the same weekday one, two and three weeks before and after.
    neighbours = [day + pd.Timedelta(weeks=w) for w in (-3, -2, -1, 1, 2, 3)]
    values = [totals[n] for n in neighbours if n in totals.index and not is_special(n)]
    return np.median(values) if len(values) >= 3 else np.nan

daily["expected_mw"] = daily["settlement_date"].map(expected_demand)
daily["difference_pct"] = ((daily["total_demand_mw"] / daily["expected_mw"] - 1) * 100).round(1)

year = daily[daily["settlement_date"].dt.year == 2026].dropna(subset=["expected_mw"])
print("Days of 2026 with an expected value:", len(year))
print("Days more than 5% above expected:", (year["difference_pct"] > 5).sum())
print("Days more than 5% below expected:", (year["difference_pct"] < -5).sum())
```

**Output:**

```
Days of 2026 with an expected value: 332
Days more than 5% above expected: 49
Days more than 5% below expected: 14
```

Of the `332` days of 2026, `49` were more than 5% above the expected demand and only `14` were more than 5% below it. Demand rises above its usual level more often than it falls below it.

### Picking the Most Unusual Days

A cold spell of five days would fill most of a top ten list on its own. So the script first keeps the most unusual day of each calendar week and then takes the twelve weeks with the largest differences, whether up or down.

```python
year = year.copy()
year["week"] = year["settlement_date"].dt.isocalendar().week
year["size"] = year["difference_pct"].abs()

# The most unusual day of each week, so one cold spell does not fill the whole list
unusual = (year.loc[year.groupby("week")["size"].idxmax()]
           .nlargest(12, "size")
           .sort_values("settlement_date")
           .reset_index(drop=True))
unusual["weekday"] = unusual["settlement_date"].dt.day_name()
unusual["bank_holiday"] = unusual["settlement_date"].map(bank_holidays).fillna("")
unusual[["settlement_date", "weekday", "total_demand_mw", "expected_mw", "difference_pct", "bank_holiday"]]
```

**Output:**

<img src="images\img2-unusual-days.png">

Nine of the twelve days had more demand than expected, led by Monday, January 5, at `13.6%` above the expected `35,372` MW. The three days with less demand than expected are all bank holidays: New Year's Day at `-12.4%`, Easter Monday at `-11.1%` and the Early May bank holiday at `-9.9%`. These three days are a useful test, because we know their cause from the bank holiday list, and Claude only knows what it finds on the web.


## Asking Claude to Explain the Days

Claude's training data stops at a fixed date, so it may know nothing about the weather of a day in 2026. With the web search tool, Claude searches the web during the request, reads the results and answers with what it found. The search runs on Anthropic's servers, so we do not need a search API of our own. Each search costs $10 per 1,000 searches, and the text of the results counts as input tokens.

### Writing the Instructions

The system prompt asks Claude to search for the weather and the events of the given date before it answers, to give the most likely cause, and to say so when it finds no clear cause. `EXPLANATION_SCHEMA` turns on structured outputs, so every answer is JSON with three fields: a `cause` from a fixed list, a short `explanation` and the `sources`, which are the URLs Claude used.

`WEB_SEARCH` describes the tool. `web_search_20260318` is the newest version of the web search tool, `max_uses` allows at most five searches per day, and `user_location` tells the search engine that the question is about Great Britain, which helps it find British news.

`explain_day` builds the question from the numbers of one day and sends it to Claude. A long search can end a request early with the stop reason `pause_turn`. In that case, the loop sends Claude's reply back, and Claude continues the same answer. The function adds up the tokens and searches of all requests of a day, and `cost` turns them into dollars. Every request in this article goes to Claude Sonnet 5.5. Switching to a different Claude model only takes a new `model` string in `explain_day`.

```python
SYSTEM_PROMPT = """You explain unusual days in the electricity demand of Great Britain.
Before you answer, search the web for news about the weather and about events in Great Britain on that date.
Give the most likely cause in two or three sentences, with the facts you found, and list the URLs you used.
If you cannot find a clear cause, say so and choose "other"."""

EXPLANATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["cause", "explanation", "sources"],
    "properties": {
        "cause": {"type": "string", "enum": ["cold weather", "hot weather", "public holiday",
                                             "sports or TV event", "storm or power cut", "other"]},
        "explanation": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
}

WEB_SEARCH = {
    "type": "web_search_20260318",
    "name": "web_search",
    "max_uses": 5,
    "user_location": {"type": "approximate", "country": "GB", "timezone": "Europe/London"},
}

client = anthropic.Anthropic(max_retries=5)

def explain_day(row):
    direction = "above" if row["difference_pct"] > 0 else "below"
    question = (
        f"{row['settlement_date']:%A %d %B %Y}: electricity demand in Great Britain averaged "
        f"{row['total_demand_mw']:,.0f} MW. That is {abs(row['difference_pct']):.1f}% {direction} the "
        f"{row['expected_mw']:,.0f} MW we expected from the same weekday in the three weeks before and after. "
        f"Why was demand so different on this day?"
    )
    messages = [{"role": "user", "content": question}]
    searches = input_tokens = output_tokens = 0
    while True:
        response = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            tools=[WEB_SEARCH],
            output_config={"format": {"type": "json_schema", "schema": EXPLANATION_SCHEMA}},
            messages=messages,
        )
        if response.usage.server_tool_use:
            searches += response.usage.server_tool_use.web_search_requests
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        if response.stop_reason != "pause_turn":
            break
        # A long search can pause the turn. Sending the reply back lets Claude continue where it stopped.
        messages.append({"role": "assistant", "content": response.content})

    # The JSON answer is in the last text block, after the search results.
    answer = json.loads([block.text for block in response.content if block.type == "text"][-1])
    answer.update(web_searches=searches, input_tokens=input_tokens, output_tokens=output_tokens)
    return answer

def cost(input_tokens, output_tokens, searches):
    # Claude Sonnet 5.5: $2 per million input tokens and $10 per million output tokens; $10 per 1,000 searches
    return (input_tokens * 2 + output_tokens * 10) / 1e6 + searches * 0.01
```

### Testing One Day

Before we explain all twelve days, we try the function on Friday, June 26, which was `11.6%` above the expected demand.

```python
test_day = unusual.loc[unusual["settlement_date"] == "2026-06-26"].iloc[0]
answer = explain_day(test_day)

print("Cause:", answer["cause"])
print("Explanation:", answer["explanation"])
print("Sources:")
for source in answer["sources"]:
    print("  ", source)
print(f"Searches: {answer['web_searches']} | Tokens: {answer['input_tokens']} in, {answer['output_tokens']} out | "
      f"Cost: ${cost(answer['input_tokens'], answer['output_tokens'], answer['web_searches']):.3f}")
```

**Output:**

```
Cause: hot weather
Explanation: 26 June 2026 was one of the hottest days ever recorded in the UK, on day six or seven of a heatwave. The Met Office had a red extreme heat warning in force for parts of England, and a provisional June record of about 37.7 °C was set at Lingwood in Norfolk. Fans and air conditioning pushed demand up, and the system operator issued a second summer supply warning for Friday evening. Overnight demand was also 4–8 GW above the usual June range between 23 and 26 June, which fits a heat-driven rise.
Sources:
   https://www.metoffice.gov.uk/blog/2026/june-2026-heatwave-a-recap-of-the-temperature-records
   https://en.wikipedia.org/wiki/2026_United_Kingdom_heatwaves
   https://www.rigzone.com/news/wire/uk_grid_issues_another_supply_warning-26-jun-2026-184002-article/
   https://londonlovesbusiness.com/national-grid-issues-fresh-warning-as-millions-turn-up-fans-and-air-con/
   https://modoenergy.com/research/en/gb-blog-itsdo-transmission-national-system-demand-data-great-britain-ko
   https://www.newshub.co.uk/news/2026/06/25/met-office-extends-red-heat-warning-what-you-need-to-know/
Searches: 5 | Tokens: 34879 in, 953 out | Cost: $0.129
```

Claude found that June 26 fell in a record-breaking heatwave, with red extreme heat warnings and a new June temperature record of about 37.7 °C in Norfolk. It connects the extra demand to fans and air conditioning and lists six sources, among them the Met Office summary of the June temperature records. The answer needed `5` searches, `34,879` input tokens and `953` output tokens, for about 13 cents. Most of the input tokens are the search results that Claude read.

### Explaining All Twelve Days

The following loop sends all twelve days to Claude, one after the other, and prints the cause of each day. We then join the answers to the table of unusual days and keep the sources as one text value, because GridDB stores them in a `STRING` column.

```python
answers = []
started = time.time()
for _, row in unusual.iterrows():
    answer = explain_day(row)
    answers.append(answer)
    print(f"{row['settlement_date']:%Y-%m-%d} {row['difference_pct']:+5.1f}%  {answer['cause']:<18} "
          f"({answer['web_searches']} searches)")

explained = pd.concat([unusual.reset_index(drop=True), pd.DataFrame(answers)], axis=1)
explained["sources"] = explained["sources"].apply(lambda urls: " ".join(urls))
print(f"\n{len(explained)} days in {(time.time() - started) / 60:.1f} minutes, "
      f"{explained['web_searches'].sum()} searches, "
      f"${cost(explained['input_tokens'].sum(), explained['output_tokens'].sum(), explained['web_searches'].sum()):.2f} in total")
```

**Output:**

```
2026-01-01 -12.4%  public holiday     (4 searches)
2026-01-05 +13.6%  cold weather       (4 searches)
2026-02-15  +8.2%  cold weather       (5 searches)
2026-02-18  +9.9%  cold weather       (5 searches)
2026-03-29 +10.8%  cold weather       (5 searches)
2026-04-06 -11.1%  public holiday     (3 searches)
2026-05-04  -9.9%  public holiday     (3 searches)
2026-06-26 +11.6%  hot weather        (2 searches)
2026-10-24  +9.9%  storm or power cut (4 searches)
2026-11-13 +11.9%  cold weather       (2 searches)
2026-11-22 +10.4%  cold weather       (4 searches)
2026-11-23 +11.0%  cold weather       (4 searches)

12 days in 2.3 minutes, 45 searches, $1.42 in total
```

The twelve explanations took `2.3` minutes and `45` searches and cost `$1.42` in total. Claude names cold weather for seven days, a public holiday for three, hot weather for one and a storm for one.


## Storing the Explanations in GridDB

The next script writes the twelve answers into the `demand_explanations` container, in the column order of the container.

```python
columns = [c["name"] for c in containers["demand_explanations"][2]]
explanation_upload = explained[columns].copy()
explanation_upload["settlement_date"] = to_griddb_time(explanation_upload["settlement_date"])
insert_rows("demand_explanations", explanation_upload)
```

**Output:**

```
demand_explanations: inserted 12 / 12 rows
```

All `12` explanations are now in GridDB, next to the half-hourly data they explain.


## Reading the Explanations with SQL

With the answers in GridDB, we can count and filter them with SQL like any other data. The first query groups the days by the cause Claude found.

```python
by_cause = sql_df("""
    SELECT cause,
           COUNT(*) AS days,
           ROUND(AVG(difference_pct), 1) AS average_difference_pct,
           SUM(web_searches) AS searches
    FROM demand_explanations
    GROUP BY cause
    ORDER BY days DESC
""")
print(by_cause.to_string(index=False))
```

**Output:**

```
             cause  days  average_difference_pct  searches
      cold weather     7                    10.8        29
    public holiday     3                   -11.1        10
       hot weather     1                    11.6         2
storm or power cut     1                     9.9         4
```

Cold weather is the most common cause, with `7` days and an average difference of `+10.8%`. These seven days also took `29` of the `45` searches, while the three holidays needed `10` searches and the heatwave only `2`.

The next query checks Claude against the official list. It selects the days that are bank holidays according to GOV.UK and shows the cause Claude gave them.

```python
holiday_check = sql_df("""
    SELECT STRFTIME('%Y-%m-%d', settlement_date) AS day, bank_holiday, cause, difference_pct
    FROM demand_explanations
    WHERE bank_holiday <> ''
    ORDER BY settlement_date
""")
print(holiday_check.to_string(index=False))
```

**Output:**

```
       day           bank_holiday          cause  difference_pct
2026-01-01         New Year’s Day public holiday           -12.4
2026-04-06          Easter Monday public holiday           -11.1
2026-05-04 Early May bank holiday public holiday            -9.9
```

Claude gave the cause `public holiday` to all `3` bank holidays, so it agrees with the official list every time.

The last query prints all twelve explanations in date order.

```python
report = sql_df("""
    SELECT STRFTIME('%Y-%m-%d', settlement_date) AS day, difference_pct, cause, explanation
    FROM demand_explanations
    ORDER BY settlement_date
""")
for _, row in report.iterrows():
    print(f"{row['day']} ({row['difference_pct']:+.1f}%) {row['cause'].upper()}")
    print(f"  {row['explanation']}")
    print()
```

**Output (partial screenshot):**

<img src="images\img3-claude-explanations.png">

The explanations name concrete facts, such as snow and ice warnings on January 5, a Six Nations rugby match on February 15 and snow in County Durham on November 23. Claude also says when it is not sure. For several days it writes that cold weather is the most likely cause, not a confirmed one, because it found weather reports but no report about electricity demand. For January 5, it warns that the comparison weeks are close to Christmas and may make the expected demand too low. Our rule already leaves out Christmas Eve to New Year's Day, but Monday, December 22 is still one of the six comparison days, so the warning is partly right. The sources are worth a look, too. For March 29, two of the six sources Claude used were weak, one of them a satire blog, so check the sources before you use an explanation for anything important.


## Visualizing the Results

We draw three charts with Matplotlib. Each chart reads its data from GridDB or from the DataFrames we built above, and the notebook saves each one in the `images` folder.

#### Chart 1: Daily Demand in 2026 and the Unusual Days

The first chart shows the total demand and the expected demand for every day of 2026. The twelve unusual days are marked in the color of the cause Claude found.

```python
COLORS = {"cold weather": "tab:blue", "hot weather": "tab:red", "public holiday": "tab:green",
          "sports or TV event": "tab:purple", "storm or power cut": "tab:brown", "other": "tab:gray"}

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(year["settlement_date"], year["total_demand_mw"] / 1000, color="black", linewidth=1, label="Demand")
ax.plot(year["settlement_date"], year["expected_mw"] / 1000, color="gray", linestyle="--", linewidth=1, label="Expected")
for cause, group in explained.groupby("cause"):
    ax.scatter(group["settlement_date"], group["total_demand_mw"] / 1000, s=70, color=COLORS[cause], zorder=3, label=cause)
for _, row in explained.iterrows():
    offset = 12 if row["difference_pct"] > 0 else -18
    ax.annotate(row["settlement_date"].strftime("%b %d"), (row["settlement_date"], row["total_demand_mw"] / 1000),
                textcoords="offset points", xytext=(0, offset), ha="center", fontsize=8)
ax.set_ylabel("Average demand (GW)")
ax.set_title("Daily electricity demand in Great Britain in 2026, with the twelve most unusual days")
ax.legend(loc="upper right", fontsize=9, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/img4-daily-demand-2026.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img4-daily-demand-2026.png">

The demand follows the seasons, from `40.5` GW on Tuesday, January 6 to `24.3` GW on Sunday, August 23, and the weekly pattern of weekdays and weekends is clear in every month. The expected demand follows the same pattern, which is why the unusual days stand out. Eight of the twelve days fall between November and March, when cold weather can lift demand well above its usual level.

#### Chart 2: Half-Hourly Demand on June 26

The second chart looks at the hot day of June 26 in detail. The script reads the half-hourly total demand of June 26 and of the six Fridays around it from GridDB, and compares June 26 with the median of the other six Fridays.

```python
target = pd.Timestamp("2026-06-26")
compare_days = [target + pd.Timedelta(weeks=w) for w in (-3, -2, -1, 1, 2, 3)]
day_list = ", ".join(f"TIMESTAMP('{d:%Y-%m-%d}T00:00:00Z')" for d in [target] + compare_days)

profile = sql_df(f"""
    SELECT settlement_date, settlement_period,
           national_demand_mw + embedded_solar_mw + embedded_wind_mw AS total_demand_mw
    FROM uk_demand
    WHERE settlement_date IN ({day_list})
""")
profile["settlement_date"] = pd.to_datetime(profile["settlement_date"])
profile["hour"] = (profile["settlement_period"] - 1) / 2

that_day = profile[profile["settlement_date"] == target].sort_values("hour")
usual = profile[profile["settlement_date"] != target].groupby("hour")["total_demand_mw"].median()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(usual.index, usual / 1000, color="gray", linestyle="--", label="Median of the six other Fridays")
ax.plot(that_day["hour"], that_day["total_demand_mw"] / 1000, color="tab:red", linewidth=2, label="Friday, June 26, 2026")
ax.fill_between(usual.index, usual / 1000, that_day.set_index("hour")["total_demand_mw"].reindex(usual.index) / 1000,
                color="tab:red", alpha=0.15)
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("Hour of the day (UK time)")
ax.set_ylabel("Demand (GW)")
ax.set_title("Half-hourly demand on June 26 compared with a normal Friday")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/img5-june-26-half-hourly.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img5-june-26-half-hourly.png">

June 26 was above a normal Friday in all `48` half hours. The largest gap came at 10:30, with `37,478` MW against a usual `32,835` MW, and at the midday peak demand reached `38,509` MW instead of `34,302` MW. Demand was also about `3,300` MW higher at midnight, so the heat kept demand up at night as well, as Claude's explanation of the heatwave suggests.

#### Chart 3: Difference from the Expected Demand

The third chart sorts the twelve days by their difference from the expected demand and labels each bar with the cause.

```python
bars = explained.sort_values("difference_pct")
labels = bars["settlement_date"].dt.strftime("%a %b %d")

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(labels, bars["difference_pct"], color=[COLORS[c] for c in bars["cause"]])
for y, (value, cause) in enumerate(zip(bars["difference_pct"], bars["cause"])):
    ax.text(value + (0.3 if value > 0 else -0.3), y, f"{value:+.1f}%  {cause}",
            va="center", ha="left" if value > 0 else "right", fontsize=9)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlim(bars["difference_pct"].min() - 9, bars["difference_pct"].max() + 9)
ax.set_xlabel("Difference from the expected demand (%)")
ax.set_title("The twelve most unusual days of 2026 and the cause Claude found")
plt.tight_layout()
plt.savefig("images/img6-difference-by-cause.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.show()
```

**Output:**

<img src="images\img6-difference-by-cause.png">

The chart splits the year into two groups. Every day with more demand than expected has a weather cause, and every day with less demand is a bank holiday. The cold days of January and November are the largest increases, at up to `+13.6%`, and the heatwave of June 26 is the only summer day among them.


## Conclusion

In this article, we stored almost two years of half-hourly electricity demand from NESO in a GridDB time series container, calculated the daily demand with SQL and compared every day of 2026 with the same weekday in the surrounding weeks. Claude explained the twelve most unusual days with its web search tool. It named the correct cause for all three bank holidays, linked nine high-demand days to cold weather, a heatwave and a storm, and gave its sources for every answer. The whole run took `45` searches and cost `$1.42`.

You can use the same steps for other time series that react to events, such as website traffic, sales of a shop or the number of trips in a bike share system. You can also run the search every week on the newest NESO data and keep adding the explanations to GridDB, so that the reasons behind unusual days are stored next to the data.

You can find the notebook for this article in my [GitHub repository of GridDB articles](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Explaining%20Unusual%20Electricity%20Demand%20with%20Claude%20and%20GridDB). If GridDB gives you trouble, the GridDB team answers questions on Stack Overflow that carry the `griddb` tag.
