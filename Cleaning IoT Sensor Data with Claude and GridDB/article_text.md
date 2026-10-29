Wireless sensors are cheap and easy to install, but they do not always send correct data. For example, a sensor with a weak battery can report 122 degrees Celsius from an office. It can also repeat the same value for hours or send a humidity reading below zero. If these readings are stored in a database, every average, chart, and alert built on them is wrong. However, finding the bad readings manually among hundreds of thousands of rows takes a lot of time. You can use an AI model like [Claude](https://platform.claude.com/docs/en/models/overview) to check each batch of sensor data before you store it in a database like [GridDB](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/). This way, you keep the readings you can trust and set the rest aside for review.

In this article, we will use the Claude API from [Anthropic](https://www.anthropic.com/) to check IoT sensor data before storing it in GridDB Cloud. You will work with a week of readings from 54 sensors in the Intel Berkeley Research lab, which measure temperature, humidity, light, and battery voltage. We will split the readings into batches, one per sensor per day. Claude will review a short statistical profile of each batch and decide whether to keep it, fix it, or quarantine it. The clean readings, the quarantined readings, and a log of every decision go into three GridDB containers. You will then query the results with SQL and ask Claude which sensors need maintenance first. Finally, you will use Claude to create matplotlib charts that show how the health of the network changed over the week.


**Prerequisites**:
Before you start, you need the following:

* A GridDB Cloud account. You can subscribe to GridDB Cloud on the [Microsoft Azure Marketplace](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/2812187.griddb_cloud_payasyougo). You can start with the free plan and move to a paid plan when your workload grows. This [Azure Marketplace guide](https://www.griddb.net/en/blog/griddb-cloud-azure-marketplace/) explains the sign-up process. Once your database is ready, you can follow the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) to add a database user and whitelist your machine's IP address.
* An [Anthropic API key](https://platform.claude.com/). You can create an API key in the Anthropic console.
* Java installed on your machine. We run SQL queries on GridDB with its JDBC driver, and the driver is written in Java. Therefore, you need Java and the JDBC jar files, which you can download from the GridDB Cloud dashboard. We explain how to get these files in the JDBC section.

You can access GridDB Cloud with the Web API, JDBC, or the native GridDB client. Here, we insert the sensor data with the Web API because it only needs the `requests` library, and then run SQL queries with JDBC.

Note: You can download the complete code for this article from my [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Cleaning%20IoT%20Sensor%20Data%20with%20Claude%20and%20GridDB).


## Installing and Importing Required Libraries

The following script installs the libraries we need for this article. The `python-dotenv` library reads our credentials from the `.env` file, and the `anthropic` library sends requests to Claude. We use `JPype1` and `jaydebeapi` to connect Python with the GridDB JDBC driver. We also use `pydantic` to define the format of Claude's answers. You do not need to install it separately because it comes with `anthropic`.

```
!pip install python-dotenv
!pip install anthropic
!pip install JPype1
!pip install jaydebeapi
```

Next, run the script below to import the required libraries.

```python
import os
import re
import glob
import json
import base64
import urllib.parse
from typing import Literal
from concurrent.futures import ThreadPoolExecutor

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import jpype
import jaydebeapi
import anthropic
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()

%matplotlib inline
```


## Importing the Intel Lab Sensor Data

We use the [Intel Berkeley Research Lab sensor data](https://db.csail.mit.edu/labdata/labdata.html) in this tutorial. It was collected by Peter Bodik, Wei Hong, Carlos Guestrin, Sam Madden, Mark Paskin, and Romain Thibaux. Between February 28 and April 5, 2004, 54 sensors in the lab reported temperature, humidity, light, and battery voltage about once every 31 seconds. The full log contains about 2.3 million readings. It includes many of the faults that are common in real IoT data, which makes it a good dataset for testing an automated data quality check.

The script below downloads the compressed log and reads it into a pandas DataFrame. The file has no header row, so we pass the column names ourselves.

```python
DATA_URL = "https://db.csail.mit.edu/labdata/data.txt.gz"

columns = ["date", "time", "epoch", "sensor_id", "temperature", "humidity", "light", "voltage"]
raw = pd.read_csv(DATA_URL, sep=r"\s+", names=columns, header=None)
print("Raw shape:", raw.shape)
```

**Output:**
```
Raw shape: (2313682, 8)
```

The above output shows that the raw file contains `2,313,682` readings in eight columns. The columns are the date, the time, an `epoch` counter, the sensor ID, and the four measurements. Each sensor increases its `epoch` counter with every reading.

We will use one week of data, from March 17 to 23, 2004. This is when the sensor batteries start to run out, so the week contains both healthy and failing sensors. The following script keeps those seven days, builds a timestamp from the date and time columns, and drops the one reading that has no sensor ID. It also adds a `reading_id`, which later serves as the row key in GridDB. Finally, it saves the week as a compressed CSV file.

```python
# We keep one week, March 17 to 23, when the sensor batteries start to run out.
week = raw[raw["date"].between("2004-03-17", "2004-03-23")].copy()
week["ts"] = pd.to_datetime(week["date"] + " " + week["time"], format="ISO8601")

# A row without a sensor ID cannot be traced back to a sensor, so we drop it.
week = week.dropna(subset=["sensor_id"])
week["sensor_id"] = week["sensor_id"].astype("int64")

# A LONG reading_id identifies every reading, whichever container it ends up in.
week = week.sort_values(["sensor_id", "ts"]).reset_index(drop=True)
week.insert(0, "reading_id", np.arange(len(week), dtype="int64"))
week = week[["reading_id", "sensor_id", "ts", "epoch", "temperature", "humidity", "light", "voltage"]]

week.to_csv("intel_lab_week.csv.gz", index=False)
print("Week shape:", week.shape)
week.head()
```

**Output:**

<img src="images\img1-intel-lab-week.png">

The week contains `499,052` readings. Each row holds the sensor ID, a timestamp, the `epoch` counter, and the four measurements. These are the temperature in degrees Celsius, the relative humidity in percent, the light level in lux, and the battery voltage. The first rows come from sensor 1 just after midnight on March 17, with about `23` degrees and `2.49` volts.

### Spotting the Problems in the Raw Data

Before we use Claude, let's count the problems with a few pandas checks. The lab is an office, so a working sensor should never read below 10 or above 40 degrees Celsius. Relative humidity also has to stay between 0 and 100%.

```python
temp_ok = week["temperature"].between(10, 40)

problems = pd.Series({
    "readings": len(week),
    "sensors": week["sensor_id"].nunique(),
    "readings from unregistered sensor IDs": int((week["sensor_id"] > 54).sum()),
    "temperature outside 10 to 40 C": int((~temp_ok).sum()),
    "temperature stuck at 122.153 C": int((week["temperature"].round(3) == 122.153).sum()),
    "humidity outside 0 to 100%": int((~week["humidity"].between(0, 100)).sum()),
    "missing voltage": int(week["voltage"].isna().sum()),
})
print(problems.to_string())
```

**Output:**
```
readings                                 499052
sensors                                      49
readings from unregistered sensor IDs         1
temperature outside 10 to 40 C            99666
temperature stuck at 122.153 C            65086
humidity outside 0 to 100%                30101
missing voltage                           21483
```

The output shows that about one in five readings (`99,666` of `499,052`) has a temperature outside 10 to 40 degrees. Of these, `65,086` are exactly 122.153 degrees, the value that a dead sensor in this network keeps reporting. There are also `30,101` impossible humidity values and `21,483` readings with no voltage. Finally, one reading comes from a sensor ID above 54, which cannot exist in a network of 54 sensors.

The dataset page notes that voltage and temperature move together. The next script checks how the bad temperatures relate to the battery voltage.

```python
# Share of impossible temperatures at each battery voltage level
bands = pd.cut(week["voltage"], [0, 2.25, 2.3, 2.35, 2.4, 2.45, 3.0])
voltage_check = (week.assign(bad_temperature=~temp_ok)
                     .groupby(bands, observed=True)["bad_temperature"]
                     .agg(readings="size", bad_pct=lambda s: round(s.mean() * 100, 1)))
print(voltage_check.to_string())
```

**Output:**
```
             readings  bad_pct
voltage
(0.0, 2.25]     35609     92.7
(2.25, 2.3]     45894     71.3
(2.3, 2.35]     90111     33.2
(2.35, 2.4]     93200      1.8
(2.4, 2.45]    116867      0.0
(2.45, 3.0]     95888      0.0
```

Above 2.4 volts, almost every temperature is valid. Only `5` of the `212,755` readings fall outside the range, which rounds to `0.0%` in the table. Between 2.35 and 2.4 volts, `1.8%` of the readings are bad. The share jumps to `33.2%` between 2.3 and 2.35 volts and to `92.7%` at 2.25 volts and below. In other words, bad readings become common below about 2.35 volts, and below 2.25 volts almost all readings are wrong.

Range checks like these find the obvious problems. However, they cannot tell the difference between a single bad reading and a sensor that is about to fail. They also miss a sensor whose temperature slowly rises during the day while staying inside the valid range. In the next section, we will use Claude to make these decisions.

## Checking Sensor Batches with Claude

The quality check has three parts. First, we split the readings into batches. Next, we turn each batch into a short text profile. Finally, we ask Claude to return a decision for every profile in a fixed format.

### Splitting the Readings into Batches

A batch holds one sensor's readings for one day, similar to the daily upload you would get from a sensor gateway. The script below gives every reading a `batch_id` and splits the week into a list of batches.

```python
# One batch holds one sensor's readings for one day.
week["batch_date"] = week["ts"].dt.normalize()
week.insert(1, "batch_id", week.groupby(["batch_date", "sensor_id"]).ngroup().astype("int64"))

batches = [batch for _, batch in week.groupby("batch_id")]
sizes = pd.Series([len(batch) for batch in batches])

print(f"{len(batches)} batches from {week['sensor_id'].nunique()} sensors over {week['batch_date'].nunique()} days")
print(f"Readings per batch: min {sizes.min()}, median {int(sizes.median())}, max {sizes.max()}")
```

**Output:**
```
333 batches from 49 sensors over 7 days
Readings per batch: min 1, median 1495, max 2613
```

The week is divided into `333` batches from the 48 sensors that reported that week, plus the unknown ID. A typical batch holds about `1,500` readings. The smallest batch holds a single reading, the one from sensor `6485`.

### Profiling Each Batch

A batch has around 1,500 readings, and Claude does not need to see every one of them to judge the batch. Raw rows would also cost more tokens and make the answers less reliable. So the `profile_batch` function describes each batch in a few lines of statistics computed with pandas. We then pass this profile to the model. The script also defines a small `find_batch` helper and prints the profile of one batch, from sensor 43 on March 19.

```python
VALID_RANGES = {"temperature": (10, 40), "humidity": (0, 100), "voltage": (2.0, 3.0)}

def longest_repeat(values):
    """Length and value of the longest run of one repeated value."""
    run_ids = (values != values.shift()).cumsum()
    run_lengths = run_ids.value_counts()
    return int(run_lengths.max()), values[run_ids == run_lengths.idxmax()].iloc[0]

def profile_batch(batch):
    """Describe one batch in a few lines of text that Claude can review."""
    batch = batch.sort_values("ts")
    sensor_id = batch["sensor_id"].iloc[0]
    lines = [
        f"Sensor {sensor_id} on {batch['ts'].iloc[0]:%Y-%m-%d}: {len(batch)} readings "
        f"between {batch['ts'].min():%H:%M} and {batch['ts'].max():%H:%M}",
        f"Registered sensor ID: {'yes' if 1 <= sensor_id <= 54 else 'no'}",
    ]
    for col in ["temperature", "humidity", "voltage", "light"]:
        values = batch[col].dropna()
        if values.empty:
            lines.append(f"{col}: all {len(batch)} values missing")
            continue
        line = (f"{col}: min {values.min():.2f}, 5th pct {values.quantile(0.05):.2f}, "
                f"median {values.median():.2f}, 95th pct {values.quantile(0.95):.2f}, "
                f"max {values.max():.2f} | missing {batch[col].isna().sum()}")
        if col in VALID_RANGES:
            low, high = VALID_RANGES[col]
            outside = values[(values < low) | (values > high)]
            first = f", first at {batch.loc[outside.index, 'ts'].min():%H:%M}" if len(outside) else ""
            line += f" | outside {low} to {high}: {len(outside)} ({len(outside) / len(values):.1%}){first}"
        if col in ("temperature", "humidity"):
            run_length, run_value = longest_repeat(values)
            line += (f" | longest run of one repeated value: {run_length} ({run_value:.2f})"
                     f" | largest jump between readings: {values.diff().abs().max():.2f}")
        if col == "voltage":
            tenth = max(1, len(values) // 10)
            line += (f" | median of first and last 10% of readings: {values.iloc[:tenth].median():.2f} -> "
                     f"{values.iloc[-tenth:].median():.2f}")
        lines.append(line)

    # The temperature through the day, and how far the late evening sits above the early morning
    temps = batch.dropna(subset=["temperature"])
    hours = temps["ts"].dt.hour
    if len(temps):
        by_hour = temps.groupby(hours)["temperature"].median()
        lines.append("temperature by hour (median): " + ", ".join(f"{h}h {t:.1f}" for h, t in by_hour.items()))
    early, late = temps.loc[hours <= 1, "temperature"], temps.loc[hours >= 22, "temperature"]
    if len(early) and len(late):
        lines.append(f"evening rise (median 22:00-24:00 minus median 00:00-02:00): {late.median() - early.median():+.2f}")
    return "\n".join(lines)

def find_batch(sensor_id, day):
    return week[(week["sensor_id"] == sensor_id) & (week["batch_date"] == day)]

print(profile_batch(find_batch(43, "2004-03-19")))
```

**Output:**
```
Sensor 43 on 2004-03-19: 1395 readings between 00:00 and 23:59
Registered sensor ID: yes
temperature: min 18.03, 5th pct 18.14, median 21.17, 95th pct 25.12, max 385.57 | missing 0 | outside 10 to 40: 1 (0.1%), first at 13:22 | longest run of one repeated value: 6 (20.18) | largest jump between readings: 360.83
humidity: min 0.58, 5th pct 36.27, median 43.59, 95th pct 48.19, max 48.55 | missing 0 | outside 0 to 100: 0 (0.0%) | longest run of one repeated value: 11 (43.32) | largest jump between readings: 37.95
voltage: min 2.39, 5th pct 2.39, median 2.41, 95th pct 2.45, max 2.47 | missing 141 | outside 2.0 to 3.0: 0 (0.0%) | median of first and last 10% of readings: 2.41 -> 2.40
light: min 0.46, 5th pct 0.46, median 158.24, 95th pct 713.92, max 802.24 | missing 0
temperature by hour (median): 0h 20.3, 1h 20.0, 2h 19.2, 3h 18.9, 4h 18.3, 5h 18.2, 6h 18.1, 7h 18.3, 8h 20.3, 9h 22.5, 10h 25.9, 11h 24.9, 12h 25.1, 13h 24.7, 14h 24.5, 15h 23.5, 16h 23.3, 17h 22.6, 18h 23.3, 19h 22.6, 20h 22.1, 21h 21.7, 22h 21.2, 23h 20.9
evening rise (median 22:00-24:00 minus median 00:00-02:00): +0.92
```

Each profile has the following parts:

* **Header.** The sensor, the day, the number of readings, and the time span they cover.
* **Registered sensor ID.** Whether the ID falls between 1 and 54.
* **Temperature and humidity.** The minimum, 5th percentile, median, 95th percentile, and maximum; the number of missing values; the number of values outside the valid range and the time of the first one; the longest run of one repeated value, which exposes a frozen sensor; and the largest jump between two readings in a row, which exposes spikes.
* **Voltage.** The same spread of values, the missing and out-of-range counts, and the median of the first and last 10% of the day's readings, which shows how fast the battery is draining.
* **Light.** The spread of values and the number of missing ones. We skip the other checks for light, because it can stay on one value for hours when the lab lights are off.
* **Temperature by hour.** The median temperature for each hour of the day, followed by the evening rise: how far the median between 22:00 and midnight sits above the median between midnight and 02:00.

The profile printed above shows that sensor 43 on March 19 is a healthy sensor with one bad reading. This reading is a temperature of `385.57` degrees at 13:22, a jump of `360.83` degrees from the reading before it. The profile also shows `141` missing voltage values. The voltage values the sensor did report stay between `2.39` and `2.47` volts. The hourly temperatures follow a normal office day: `18.1` degrees at 6:00, `25.9` degrees at 10:00, and `20.9` degrees at 23:00. Therefore, the evening rise is only `+0.92` degrees. With only eight lines, the profile gives Claude the information it needs to judge a batch of `1,395` readings.

### Defining the Decision Format

We want every answer from Claude in the same format, so the notebook can use it without parsing free text. The `BatchDecision` class below defines this format with [Pydantic](https://docs.pydantic.dev/). Claude has to pick one of three decisions and list the issues it found from a fixed set. It also has to choose the fixes to apply and give a short reason.

```python
class BatchDecision(BaseModel):
    decision: Literal["keep", "fix", "quarantine"]
    issues: list[Literal["none", "out_of_range_values", "stuck_values", "drifting_values",
                         "low_battery", "missing_values", "unknown_sensor"]]
    fixes: list[Literal["drop_out_of_range_rows", "fill_missing_voltage"]]
    reason: str = Field(description="One or two short sentences in plain ASCII text that cite "
                                    "the numbers from the profile behind the decision.")
```

The `Literal` types limit each field to the listed values, so a reply such as "maybe" or a made-up fix name is not accepted. There are only two fixes. The `drop_out_of_range_rows` fix removes the rows outside the valid ranges. The `fill_missing_voltage` fix fills gaps in the voltage from the neighboring readings, which is safe because a battery's voltage changes slowly. We pass this class to the structured outputs feature of the Claude API. The API then returns a validated `BatchDecision` object instead of raw text.

### Creating the Batch Checker

The system prompt of the checker gives Claude the facts an engineer would know about this network. These include the number of sensors, the valid ranges, and what normal readings look like on a healthy day. We took these numbers from the days when the sensors were healthy. On a normal day, the temperature rises during working hours and falls in the evening. A sensor can repeat the same temperature up to about 40 times in a row, and some sensors keep reporting good readings below 2.35 volts. The prompt also explains when to keep, fix, or quarantine a batch. It tells Claude that a low voltage on its own only earns a `low_battery` warning. The `review_batch` function sends one profile to Claude with `client.messages.parse()` and returns the decision.

Our checker runs on Claude Sonnet 4.6. Any other Anthropic model can take its place.

```python
CHECKER_PROMPT = """You are a data quality checker for an IoT sensor network. Before a batch of readings is
stored in the database, you read a profile of the batch and decide what should happen to it.

The network has 54 sensors with IDs 1 to 54, placed around an office lab. Each sensor reports
temperature (degrees C), relative humidity (%), light (lux), and battery voltage (V) about once every
31 seconds. On days when the sensors were healthy, we measured what normal looks like:
- Temperature stays between about 17 and 33 C and humidity between about 25 and 55%. The valid ranges
  are 10 to 40 C for temperature, 0 to 100% for humidity, and 2 to 3 V for voltage.
- The temperature rises during working hours and falls back by late evening, so the median between
  22:00 and 24:00 stays within about 2.5 degrees of the median between 00:00 and 02:00. A bigger
  evening rise is the first sign of a failing sensor, even while every reading is still in range.
- A sensor can repeat the same temperature up to about 40 times in a row and the same humidity up to
  about 90 times in a row. A frozen sensor repeats one value for hundreds or thousands of readings.
- Light can stay on one value for hours when the lab lights are off.
- A low number of readings is not a problem on its own, since radio packets are often lost.

Most sensors start to report bad readings once the battery voltage falls below about 2.35 V, but some
keep working at lower voltages. Judge the readings themselves: a low voltage alone is a warning, not a
reason to quarantine.

Decide one of:
- keep: the readings are healthy and need no changes. Leave fixes empty. Set issues to ["none"], or to
  ["low_battery"] when the readings are fine but the median voltage is below 2.35 V.
- fix: most readings are fine and the problems can be repaired. drop_out_of_range_rows removes the
  rows outside the valid ranges, and fill_missing_voltage fills gaps in the voltage from the nearby
  readings.
- quarantine: the readings cannot be trusted, for example a frozen sensor, an evening rise of more
  than about 2.5 degrees, many impossible values, or a sensor ID that is not registered. Leave fixes
  empty.

In the reason, cite the numbers from the profile that drove your decision."""

client = anthropic.Anthropic()

def review_batch(profile):
    """Send one batch profile to Claude and get back a validated BatchDecision."""
    response = client.messages.parse(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=CHECKER_PROMPT,
        messages=[{"role": "user", "content": profile}],
        output_format=BatchDecision,
    )
    return response.parsed_output
```

Before checking the whole week, we test the checker on three batches. These are a healthy batch from sensor 1, the sensor 43 batch with its single spike, and sensor 19 on March 20.

```python
# A healthy batch, a batch with one bad spike, and a batch from a dying sensor
for sensor_id, day in [(1, "2004-03-17"), (43, "2004-03-19"), (19, "2004-03-20")]:
    result = review_batch(profile_batch(find_batch(sensor_id, day)))
    print(f"Sensor {sensor_id} on {day}: {result.decision.upper()}")
    print(f"  issues: {', '.join(result.issues)} | fixes: {', '.join(result.fixes) or 'none'}")
    print(f"  reason: {result.reason}\n")
```

**Output:**
```
Sensor 1 on 2004-03-17: KEEP
  issues: none | fixes: none
  reason: All 1868 readings are within valid ranges, the longest run of repeated values is 13 (well below thresholds), and the evening rise is -0.80 C, indicating no drift or sensor failure. Voltage median is 2.46 V, safely above the 2.35 V warning threshold.

Sensor 43 on 2004-03-19: FIX
  issues: out_of_range_values, missing_values | fixes: drop_out_of_range_rows, fill_missing_voltage
  reason: One temperature reading reaches 385.57 C (max jump 360.83), which is clearly out of range and needs to be dropped. Voltage has 141 missing readings but is otherwise stable around 2.41 V, so gaps can be filled from nearby values.

Sensor 19 on 2004-03-20: QUARANTINE
  issues: out_of_range_values | fixes: none
  reason: All 1750 temperature readings are 122.15 C, which is far outside the valid range of 10 to 40 C, and all 1750 humidity readings are negative (median -3.92%), both impossible values covering 100% of the batch. The sensor is effectively frozen and reporting entirely invalid data.
```

Claude keeps the healthy batch from sensor 1, noting an evening rise of `-0.80` degrees and a median voltage of `2.46` volts. It fixes the sensor 43 batch by dropping the `385.57` degree spike and filling the `141` missing voltage values. Sensor 19 on March 20 goes to quarantine. All `1,750` of its temperatures read `122.15` degrees, and its humidity is below zero. Each reason quotes the numbers from the profile, so you can see why the checker made its decision.

### Checking All Batches

With the checker working, we run it on all 333 batches. The checks do not depend on each other, so a `ThreadPoolExecutor` sends eight batches to Claude at a time. In our run, all 333 checks finished in a little over two minutes. The decisions go into a `decision_log` DataFrame, which we later store in GridDB.

```python
profiles = [profile_batch(batch) for batch in batches]

# Each check is independent, so we send eight batches to Claude at a time.
with ThreadPoolExecutor(max_workers=8) as pool:
    decisions = list(pool.map(review_batch, profiles))

decision_log = pd.DataFrame([{
    "batch_id": int(batch["batch_id"].iloc[0]),
    "sensor_id": int(batch["sensor_id"].iloc[0]),
    "batch_date": batch["batch_date"].iloc[0],
    "readings": len(batch),
    "median_voltage": round(batch["voltage"].median(), 3) if batch["voltage"].notna().any() else None,
    "decision": result.decision,
    "issues": ",".join(result.issues),
    "fixes": ",".join(result.fixes),
    "reason": result.reason,
} for batch, result in zip(batches, decisions)])

pd.crosstab(decision_log["batch_date"].dt.strftime("%Y-%m-%d"), decision_log["decision"],
            margins=True, margins_name="total")
```

**Output:**

<img src="images\img2-decisions-per-day-table.png">

The above output shows that the health of the sensor network got worse every day. On March 17, Claude kept `41` of the `48` batches, fixed `5`, and quarantined only `2`. The quarantine count then grew every day, to `5`, `6`, `10`, `18`, and `32`. On March 23, Claude quarantined `43` of the `47` batches and kept just `2`. Across the whole week, `168` batches were kept, `49` fixed, and `116` quarantined.

The next script counts how often each issue came up.

```python
# How often each issue came up (a batch can have more than one)
print(decision_log["issues"].str.split(",").explode().value_counts().to_string())
```

**Output:**
```
issues
none                   135
out_of_range_values     92
drifting_values         67
missing_values          46
low_battery             43
stuck_values            42
unknown_sensor           1
```

In total, `135` batches have no issues at all. Out-of-range values were the most common problem, found in `92` batches. They were followed by drifting values in `67` batches, missing values in `46`, low battery in `43`, and frozen values in `42`. Claude still kept `33` of the batches with a `low_battery` flag. In these batches, the readings were fine, but the battery was close to or below 2.35 volts, with medians between `2.30` and `2.41` volts. The single `unknown_sensor` flag belongs to the reading from sensor `6485`.

### Checking the Early Quarantines

Some quarantined batches do not have any out-of-range readings. Claude quarantined them because of the evening rise, which shows that a sensor is starting to fail. A range check would have stored these batches, so we will check whether Claude made the right decision. The raw file contains data after our week. Therefore, we can look at what each of these sensors reported over the next two days.

```python
# Batches that Claude quarantined even though every temperature was still inside 10 to 40 C
all_in_range = week.groupby("batch_id")["temperature"].apply(lambda s: s.between(10, 40).all())
early = decision_log[decision_log["batch_id"].map(all_in_range) & (decision_log["decision"] == "quarantine")]

# For each of them, the share of impossible temperatures from the same sensor over the next two days
known = raw.dropna(subset=["sensor_id"])
bad_share = (~known["temperature"].between(10, 40)).groupby([known["sensor_id"].astype("int64"), known["date"]]).mean()

def next_two_days(row):
    days = [(row.batch_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in (1, 2)]
    return max(bad_share.get((row.sensor_id, day), 0) for day in days)

early = early.assign(bad_share_next_2_days=early.apply(next_two_days, axis=1))
print("Quarantined with every temperature in range:", len(early))
print("Sensors with more than 30% impossible temperatures within two days:",
      int((early["bad_share_next_2_days"] > 0.3).sum()))
```

**Output:**
```
Quarantined with every temperature in range: 28
Sensors with more than 30% impossible temperatures within two days: 28
```

Claude quarantined `28` batches in which every temperature was still inside 10 to 40 degrees. All `28` came from sensors that reported more than 30% impossible temperatures within the next two days. A range check would have stored all of these batches, including readings that were already drifting upward. A simple rule cannot catch these cases because the readings were inside the valid range. Claude caught them because the temperature pattern during the day already showed that the sensor was failing.

## Storing the Checked Data in GridDB

Every batch now has a decision. In this section, we apply these decisions and load the results into GridDB Cloud. The upload goes through the Web API, so the only Python library we need for it is `requests`.

### Applying the Decisions

The `apply_decision` function turns each decision into two sets of readings: the ones we store and the ones we quarantine. A quarantined batch goes to quarantine in full. In a fixed batch, the rows that `drop_out_of_range_rows` removes go to quarantine. The `fill_missing_voltage` fix fills the voltage gaps in the rows we keep. No reading is deleted. Every reading that the check rejects is stored in the quarantine container with a `quarantine_reason`, so you can review it later.

```python
def apply_decision(batch, decision):
    """Split one batch into the readings we store and the readings we quarantine."""
    if decision.decision == "quarantine":
        return batch.iloc[0:0], batch.assign(quarantine_reason="batch_quarantined")

    stored = batch.copy()
    rejected = batch.iloc[0:0].assign(quarantine_reason="")
    if "drop_out_of_range_rows" in decision.fixes:
        in_range = (stored["temperature"].between(10, 40)
                    & stored["humidity"].between(0, 100)
                    & (stored["voltage"].between(2.0, 3.0) | stored["voltage"].isna()))
        rejected = stored[~in_range].assign(quarantine_reason="out_of_range_row")
        stored = stored[in_range].copy()
    if "fill_missing_voltage" in decision.fixes:
        stored["voltage"] = stored["voltage"].interpolate(limit_direction="both")
    return stored, rejected

stored_parts, quarantine_parts = [], []
for batch, decision in zip(batches, decisions):
    stored, rejected = apply_decision(batch, decision)
    stored_parts.append(stored)
    quarantine_parts.append(rejected)

decision_log["rows_stored"] = [len(part) for part in stored_parts]
decision_log["rows_quarantined"] = [len(part) for part in quarantine_parts]

clean_readings = pd.concat([p for p in stored_parts if len(p)], ignore_index=True)
quarantined_readings = pd.concat([p for p in quarantine_parts if len(p)], ignore_index=True)

print("Readings to store:", len(clean_readings))
print("Readings to quarantine:", len(quarantined_readings))
print(quarantined_readings["quarantine_reason"].value_counts().to_string())
```

**Output:**
```
Readings to store: 337102
Readings to quarantine: 161950
quarantine_reason
batch_quarantined    161946
out_of_range_row          4
```

The output shows that `337,102` readings go to the clean container and `161,950` readings go to quarantine. Almost all of the quarantined readings, `161,946` of them, come from whole batches. Only `4` come from fixed batches. These are the spikes that `drop_out_of_range_rows` removed. Most fixes changed values instead of removing rows, since `46` of the `49` fixed batches had their missing voltage values filled.

### Creating a GridDB Connection

Before uploading anything, we check that the **Web API** accepts our credentials. The script below reads `azure_password`, `azure_username`, and `azure_base_url` from the `.env` file and calls the `checkConnection` endpoint.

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

We got a `200`, so the database is reachable. Any other code usually points to a wrong password or an IP address that is not on the allowlist, and the [quick start guide](https://griddb.net/en/blog/griddb-cloud-quick-start-guide/) covers both fixes.

### Creating the Containers

We store the results in three containers. The `lab_readings` container holds the clean readings, `lab_quarantine` holds the rejected ones, and `lab_quality_log` holds one row per batch decision. GridDB wants to know the type of every column before we insert anything. The `type_mapping` dictionary in the script below converts pandas types into GridDB types. The `ts` and `batch_date` columns are ISO 8601 text, which pandas sees as plain strings, so we set them to `TIMESTAMP` by hand. Storing real timestamps allows the SQL queries to group the readings by hour and by day later.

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

def to_griddb_time(series):
    """GridDB reads a TIMESTAMP from an ISO 8601 string ending in Z."""
    return series.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z"

def griddb_columns(df, timestamp_cols):
    columns = []
    for col, dtype in df.dtypes.items():
        griddb_type = "TIMESTAMP" if col in timestamp_cols else type_mapping.get(str(dtype), "STRING")
        columns.append({"name": col, "type": griddb_type})
    return columns

reading_cols = ["reading_id", "batch_id", "sensor_id", "ts", "epoch",
                "temperature", "humidity", "light", "voltage"]
readings_df = clean_readings[reading_cols].copy()
quarantine_df = quarantined_readings[reading_cols + ["quarantine_reason"]].copy()
log_df = decision_log[["batch_id", "sensor_id", "batch_date", "readings", "median_voltage", "decision",
                       "issues", "fixes", "rows_stored", "rows_quarantined", "reason"]].copy()

for df, col in [(readings_df, "ts"), (quarantine_df, "ts"), (log_df, "batch_date")]:
    df[col] = to_griddb_time(df[col])

containers = {
    "lab_readings": (readings_df, griddb_columns(readings_df, {"ts"})),
    "lab_quarantine": (quarantine_df, griddb_columns(quarantine_df, {"ts"})),
    "lab_quality_log": (log_df, griddb_columns(log_df, {"batch_date"})),
}
for name, (df, columns) in containers.items():
    print(name, [f"{c['name']}:{c['type']}" for c in columns])
```

**Output:**
```
lab_readings ['reading_id:LONG', 'batch_id:LONG', 'sensor_id:LONG', 'ts:TIMESTAMP', 'epoch:LONG', 'temperature:DOUBLE', 'humidity:DOUBLE', 'light:DOUBLE', 'voltage:DOUBLE']
lab_quarantine ['reading_id:LONG', 'batch_id:LONG', 'sensor_id:LONG', 'ts:TIMESTAMP', 'epoch:LONG', 'temperature:DOUBLE', 'humidity:DOUBLE', 'light:DOUBLE', 'voltage:DOUBLE', 'quarantine_reason:STRING']
lab_quality_log ['batch_id:LONG', 'sensor_id:LONG', 'batch_date:TIMESTAMP', 'readings:LONG', 'median_voltage:DOUBLE', 'decision:STRING', 'issues:STRING', 'fixes:STRING', 'rows_stored:LONG', 'rows_quarantined:LONG', 'reason:STRING']
```

The first column of each container is a `LONG` ID that serves as the row key. This is `reading_id` in the two reading containers and `batch_id` in the log. The `batch_id` column in the reading containers links every stored or quarantined reading to the decision that sent it there.

We then create the three containers through the GridDB REST API.

```python
url = f"{base_url}/containers"

for container_name, (df, columns) in containers.items():
    payload = json.dumps({
        "container_name": container_name,
        "container_type": "COLLECTION",
        "rowkey": True,
        "columns": columns
    })
    response = requests.post(url, headers=headers, data=payload)
    print(f"{container_name} - Status Code: {response.status_code}")
```

**Output:**
```
lab_readings - Status Code: 201
lab_quarantine - Status Code: 201
lab_quality_log - Status Code: 201
```

The `201` status codes confirm the three containers have been created successfully.

### Inserting the Readings and the Decision Log

With the containers in place, we load the data. GridDB cannot store NaN, so `format_row` swaps every NaN for `None`. `insert_rows` then uploads the rows 10,000 at a time to keep the request size manageable. With a few hundred thousand readings, sending one row per request would be slow. On a pay-as-you-go plan, every request also counts toward your bill.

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
    # We send the rows in batches of 10,000 so each request stays a reasonable size.
    for i in range(0, len(rows), batch_size):
        response = requests.put(url, headers=headers, data=json.dumps(rows[i:i + batch_size]))
        if response.status_code != 200:
            print(f"Batch starting at {i} failed: {response.status_code} - {response.text}")
            break
        total_inserted += response.json().get("count", 0)
    print(f"{container_name}: inserted {total_inserted} / {len(rows)} rows")

for container_name, (df, columns) in containers.items():
    insert_rows(container_name, df)
```

**Output:**
```
lab_readings: inserted 337102 / 337102 rows
lab_quarantine: inserted 161950 / 161950 rows
lab_quality_log: inserted 333 / 333 rows
```

All `337,102` clean readings, `161,950` quarantined readings, and `333` decisions now live inside GridDB. Each count reported by GridDB is the same as the number of rows we uploaded.

## Querying the Results with SQL over JDBC

The data is loaded, so from here on we read it with SQL over JDBC. You could also do the reading with the Web API, which has its own SQL endpoint, or with the native client. Any of these methods can handle both loading and querying. We use the Web API for one job and JDBC for the other to show how the two work together on the same containers.

JDBC takes a few more steps to set up than the Web API:

* **Get the jar files.** On the Support page of the dashboard there is a download link for the GridDB Cloud libraries and plugins. Unzip it, take the driver jars from its `JDBC` folder, and put them in a `jars` folder in the same directory as your notebook.
* **Copy the provider URL.** Open the cluster Overview page and copy the "Notification Provider URL for external connection". It tells the driver where your cluster is. Save it in `.env`, next to the cluster name and the database name.
* **Use the public route.** We add `connectionRoute=PUBLIC` to the JDBC URL. Without it, the driver tries the cluster's internal address, which is not reachable from your computer.
* **Allow your IP for JDBC.** The **GRIDDB ACCESS** tab has its own Network Access list, separate from the one on the WEBAPI ACCESS tab. Your IP address must be on both lists.

The GridDB blog explains these steps in more depth in its posts on [reaching GridDB Cloud v3.2 from a local machine](https://www.griddb.net/en/blog/connecting-to-griddb-cloud-v3-2-from-your-local-dev-environment-no-vpn-no-vnet-peering) and [querying GridDB from Python with JayDeBeApi](https://griddb.net/en/blog/using-python-to-interface-with-griddb-via-jdbc-with-jaydebeapi/). For the SQL syntax, see the [GridDB SQL commands](https://docs.griddb.net/sqlreference/sql-commands-supported/) page.

### Opening the JDBC Connection

In the next script, JPype launches Java with the four core jar files on its class path, and `jaydebeapi` connects to the cluster. Java runs in UTC, which keeps the timestamps identical to the ones we inserted. Because the provider URL has a query string inside it, we encode it with `urllib.parse.quote` before building the JDBC URL. A small `sql_df` function turns the result of any query into a pandas DataFrame. To test it, we count the rows of every container.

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
    """Run a SQL query on GridDB over JDBC and return the rows as a pandas DataFrame."""
    cur = conn.cursor()
    cur.execute(query)
    cols = [str(d[0]) for d in cur.description]
    # GridDB returns text values as Java strings, so we cast them to Python strings.
    data = [[(None if v is None else v if isinstance(v, (int, float)) else str(v))
             for v in row] for row in cur.fetchall()]
    cur.close()
    return pd.DataFrame(data, columns=cols)

for table in ["lab_readings", "lab_quarantine", "lab_quality_log"]:
    print(table, sql_df(f"SELECT COUNT(*) AS n FROM {table}")["n"][0])
```

**Output:**
```
lab_readings 337102
lab_quarantine 161950
lab_quality_log 333
```

The output shows the same counts that we inserted: `337,102`, `161,950`, and `333`. JDBC sees exactly the data we uploaded through the Web API.

### Comparing Clean and Quarantined Readings

With SQL available, we can compare the two reading containers side by side. The `UNION ALL` operator stacks the results of the two `SELECT` statements into one table.

```python
comparison = sql_df("""
    SELECT 'lab_readings' AS container, COUNT(*) AS readings,
           ROUND(MIN(temperature), 2) AS min_temp, ROUND(AVG(temperature), 2) AS avg_temp,
           ROUND(MAX(temperature), 2) AS max_temp, ROUND(MIN(humidity), 2) AS min_humidity
    FROM lab_readings
    UNION ALL
    SELECT 'lab_quarantine', COUNT(*), ROUND(MIN(temperature), 2), ROUND(AVG(temperature), 2),
           ROUND(MAX(temperature), 2), ROUND(MIN(humidity), 2)
    FROM lab_quarantine
""")
print(comparison.to_string(index=False))
```

**Output:**
```
     container  readings  min_temp  avg_temp  max_temp  min_humidity
lab_quarantine    161950    -38.40     74.95    385.57       -455.45
  lab_readings    337102     14.88     21.78     32.90         23.20
```

In the clean container, the temperatures range from `14.88` to `32.90` degrees, with an average of `21.78` degrees. This is normal for an office, and the lowest humidity is `23.20%`. The quarantine container has temperatures from `-38.40` to `385.57` degrees, with an average of `74.95` degrees. Its humidity goes as low as `-455.45%`. No temperature outside 10 to 40 degrees was stored in `lab_readings`.

## Asking Claude About Sensor Health

The decision log also shows which sensors failed during the week, when they failed, and what their readings looked like before they failed. In this section, we retrieve the log from GridDB with SQL and summarize it. We then ask Claude to turn the summary into maintenance advice.

### Building a Summary of the Decision Log

We could paste all 333 log rows into the prompt, but Claude answers better from a short, organized digest, and the digest costs far fewer tokens. So we condense the log with pandas. The script below reads the log with SQL and builds the summary from it.

```python
log = sql_df("SELECT * FROM lab_quality_log ORDER BY batch_id")
log["day"] = pd.to_datetime(log["batch_date"]).dt.strftime("%m-%d")

def build_summary(log):
    parts = []
    parts.append(f"Batches checked: {len(log)} (one batch = one sensor's readings for one day)")
    parts.append(f"Sensors: {log['sensor_id'].nunique()} | Days: {log['day'].min()} to {log['day'].max()} (year 2004)")
    parts.append(f"Readings checked: {log['readings'].sum()} | stored: {log['rows_stored'].sum()} | "
                 f"quarantined: {log['rows_quarantined'].sum()}")

    # Decisions overall and per day
    parts.append(f"\n--- Decisions (batches) ---\n{log['decision'].value_counts().to_string()}")
    parts.append(f"\n--- Decisions per Day ---\n{pd.crosstab(log['day'], log['decision']).to_string()}")

    # Issues and fixes (a batch can have several)
    issues = log['issues'].str.split(',').explode().value_counts()
    parts.append(f"\n--- Issues Found ---\n{issues.to_string()}")
    fixes = log.loc[log['fixes'] != '', 'fixes'].str.split(',').explode().value_counts()
    parts.append(f"\n--- Fixes Applied ---\n{fixes.to_string()}")

    # One letter per sensor per day: K = keep, F = fix, Q = quarantine, - = no data
    grid = log.pivot_table(index='sensor_id', columns='day', values='decision', aggfunc='first')
    grid = grid.apply(lambda col: col.str[0].str.upper()).fillna('-')
    parts.append(f"\n--- Decision per Sensor per Day (K=keep, F=fix, Q=quarantine) ---\n{grid.to_string()}")

    # Median battery voltage per sensor per day
    volts = log.pivot_table(index='sensor_id', columns='day', values='median_voltage').round(2)
    parts.append(f"\n--- Median Battery Voltage per Sensor per Day (V) ---\n{volts.to_string()}")

    # The day each sensor was first quarantined, with Claude's reason
    first_q = (log[log['decision'] == 'quarantine'].sort_values('batch_id')
                  .groupby('sensor_id')[['day', 'reason']].first())
    lines = [f"sensor {s} on {r.day}: {r.reason}" for s, r in first_q.iterrows()]
    parts.append("\n--- First Quarantine per Sensor and the Reason ---\n" + "\n".join(lines))

    # Sensors that were never quarantined, with their voltage on the last day they reported
    last = log.sort_values('batch_id').groupby('sensor_id').last()
    healthy = last[~last.index.isin(first_q.index)][['day', 'median_voltage']]
    parts.append(f"\n--- Sensors Never Quarantined (last day and voltage) ---\n{healthy.to_string()}")

    return "\n".join(parts)


data_summary = build_summary(log)
print(data_summary[:600])
```

**Output:**
```
Batches checked: 333 (one batch = one sensor's readings for one day)
Sensors: 49 | Days: 03-17 to 03-23 (year 2004)
Readings checked: 499052 | stored: 337102 | quarantined: 161950

--- Decisions (batches) ---
decision
keep          168
quarantine    116
fix            49

--- Decisions per Day ---
decision  fix  keep  quarantine
day
03-17       5    41           2
03-18      11    32           5
03-19       7    35           6
03-20       8    30          10
03-21      10    20          18
03-22       6     8          32
03-23       2     2          43

--- Issues F
```

The `build_summary` function divides the decision log into nine blocks:

* **Overview counts.** The number of batches, sensors, and days, and how many readings were checked, stored, and quarantined.
* **Decisions.** How many batches Claude kept, fixed, and quarantined over the whole week.
* **Decisions per day.** The same counts for each day, which shows how the network's health changed.
* **Issues found.** How often each issue type came up across all batches.
* **Fixes applied.** How often each of the two fixes was used.
* **Decision per sensor per day.** A grid with one letter per sensor per day (`K` for keep, `F` for fix, `Q` for quarantine), so Claude can follow each sensor through the week.
* **Median battery voltage per sensor per day.** The voltage trend behind each sensor's decisions.
* **First quarantine per sensor.** The day each sensor was first quarantined, together with the reason the checker gave.
* **Sensors never quarantined.** The sensors that stayed usable all week, with their voltage on the last day they reported.

Between them, the nine blocks describe all 333 decisions, yet the whole summary is only a fraction of the size of the log.

### Creating the Sensor Health Chatbot

Now we build the chatbot around the summary. The system prompt casts Claude as a maintenance planner, includes the whole summary, and asks for numbers to support every claim. `SensorHealthChatbot` saves each exchange in `self.history`, which is why we can ask follow-up questions later.

The chatbot also uses Claude Sonnet 4.6, and you can change the model ID if you want to try another one.

```python
SYSTEM_PROMPT = f"""You are a maintenance planner for a network of 54 wireless sensors in an office lab. Each
sensor reports temperature, humidity, light, and battery voltage. Every day, a data quality checker reviewed
each sensor's readings and decided to keep them, fix them, or quarantine them. You have the summary of that
decision log for the week of March 17 to 23, 2004.

Always ground your answers in the specific numbers from the summary below. When you recommend maintenance
work, name the sensors and cite the numbers behind each choice. Keep your answers short and practical.

DATA:
{data_summary}
"""


class SensorHealthChatbot:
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


chatbot = SensorHealthChatbot()
print("Chatbot ready!")
```

**Output:**
```
Chatbot ready!
```

With this output, the chatbot is set up and has the decision log summary in its prompt.

### Ask Questions

We put three questions to the chatbot. Question 1 looks at the trend in data quality across the week. Question 2 asks which sensors broke down first and what the early signs were. Question 3 builds on that answer and asks which sensors the maintenance team should visit next.

#### Question 1: How Data Quality Changed Over the Week

```python
# Q1: How data quality changed over the week
print(chatbot.ask("How did the data quality of the network change over the week? Compare the number of "
                  "batches kept, fixed, and quarantined on the first and the last day."))
```

**Output (partial screenshot):**

<img src="images\img3-data-quality-over-week-partial-output.png">

In its answer, Claude compares the first and the last day of the week. On March 17, `41` of `48` batches were kept, about `85%` of the network, and only `2` were quarantined. On March 23, `43` of `47` batches were quarantined, about `91%`. Claude also shows that the quarantine count rose every day of the week, from `2` to `43`. It points out that sensors `29` and `48` were the only two sensors kept on all seven days. This matches the grid in Chart 2 below.

#### Question 2: The First Sensors to Fail

```python
# Q2: The first sensors to fail and their warning signs
print(chatbot.ask("Which sensors failed first, and what warning signs did their readings show in the days "
                  "before they were quarantined?"))
```

**Output (partial screenshot):**

<img src="images\img4-first-sensors-to-fail-partial-output.png">

In its answer, Claude divides the failed sensors into two groups. The first group was dead from the start, and the second showed warning signs before failing. Sensors `16` and `17` were quarantined on the first day, with every temperature frozen at `122.15` degrees. Sensors `6`, `19`, and `35` were kept on March 17 and quarantined on March 18. Their evening rises were `+4.38`, `+10.07`, and `+23.18` degrees. Claude names their battery as the common warning sign. On March 17, they read `2.38`, `2.38`, and `2.36` volts, among the lowest in the network. However, one detail is wrong. Claude says sensor 6 had the lowest voltage that day, but sensors 17, 16, 46, and 35 all had lower readings. You can catch mistakes like this by checking the model's answers against the decision log in GridDB.

#### Question 3: Which Sensors to Service Next

```python
# Q3: Follow-up that builds on the warning signs from Question 2
print(chatbot.ask("Based on those warning signs, which of the sensors that were still kept on March 23 are "
                  "most likely to fail next? List the top five in the order the team should replace "
                  "their batteries."))
```

**Output (partial screenshot):**

<img src="images\img5-sensors-to-service-next-partial-output.png">

Claude remembers the previous answer, so it builds on the warning signs from the previous answer. It notes that only four sensors, `9`, `28`, `29`, and `48`, were still sending usable data on March 23, and ranks them. Sensor `28` comes first because its voltage has been missing all week. Sensor `9` comes next, since its voltage fell from `2.53` to `2.40` volts. Sensors `29` and `48` come after that. They were clean all week, but their voltage dropped to `2.31` and `2.35` volts. Claude fills the fifth slot with sensor `53`, which was only quarantined on the last day.

#### Checking the Prediction Against the Raw Data

The raw file continues after our week, so we can check Claude's answer against what actually happened. The script below takes every sensor that was still kept or fixed on March 23. For each sensor, it finds the first later day on which more than 20% of its temperature readings fell outside 10 to 40 degrees.

```python
# The raw file runs past our week, so we can see what happened to the sensors that were
# still kept or fixed on March 23: the first later day on which more than 20% of a sensor's
# temperatures fell outside 10 to 40 C.
last_day = log[log["day"] == "03-23"].set_index("sensor_id")
still_ok = last_day[last_day["decision"] != "quarantine"].index

later = raw[raw["date"].between("2004-03-24", "2004-04-05") & raw["sensor_id"].isin(still_ok)]
bad_share = (~later["temperature"].between(10, 40)).groupby([later["sensor_id"], later["date"]]).mean()
first_bad_day = bad_share[bad_share > 0.2].reset_index().groupby("sensor_id")["date"].min()

outcome = pd.DataFrame({
    "voltage_on_mar_23": last_day.loc[still_ok, "median_voltage"],
    "first_bad_day": first_bad_day.reindex(still_ok).fillna("none"),
}).sort_values("first_bad_day")
print(outcome.to_string())
```

**Output:**
```
           voltage_on_mar_23 first_bad_day
sensor_id
9                      2.405    2004-03-25
28                       NaN    2004-03-25
29                     2.311    2004-03-25
48                     2.348    2004-03-25
```

The output shows that all four sensors that were still usable on March 23 crossed the 20% line on March 25. This is two days after the end of our week. Since all four sensors failed on the same day, we cannot check the order in which Claude ranked them. However, the check confirms that every sensor Claude flagged stopped sending usable temperatures within two days.

## Visualizing the Results

Claude can draw charts too. The `generate_and_run_chart` function in the script below receives two inputs: a small DataFrame from a SQL query and a sentence that describes the chart. Claude answers with matplotlib code, and the function removes any markdown fences before running it. The input of every chart is the output of a `GROUP BY` query, so the charts show the database's numbers and nothing else.

```python
def generate_and_run_chart(df, request, save_path=None):
    """Ask Claude to write matplotlib code for an already aggregated DataFrame,
    then run that code. The data comes from a SQL query on GridDB, so the chart is
    built straight from what the database returned."""
    prompt = f"""I have a small pandas DataFrame named `chart_df` that I already aggregated with a GridDB SQL query.

Columns and dtypes:
{df.dtypes.to_string()}

The complete data:
{df.to_csv(index=False)}

Write Python code using pandas and matplotlib to: {request}

RULES:
- Return ONLY Python code, no markdown fences, no explanation
- The DataFrame is available as `chart_df`; matplotlib.pyplot is imported as plt
- Use a figure size around (10, 6)
- Always include plt.tight_layout() and plt.show()
- Add a clear title and axis labels"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=3000,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text
    code = re.sub(r'^```python\s*', '', raw, flags=re.MULTILINE)
    code = re.sub(r'^```\s*$', '', code, flags=re.MULTILINE).strip()
    # We save and show the figure ourselves, so drop any plt.show() the model added.
    code = re.sub(r'^\s*plt\.show\(\)\s*$', '', code, flags=re.MULTILINE)

    globals()["chart_df"] = df
    exec(code, globals())
    if save_path:
        plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.show()
```

For each chart, `sql_df` runs the aggregation and hands the DataFrame to `generate_and_run_chart`. The chart description can also include colors. In the first two charts, green stands for keep, amber for fix, and red for quarantine. Let's plot five views of the results, starting with the decisions per day.

#### Chart 1: Checker Decisions per Day

```python
# Chart 1: batches kept, fixed, and quarantined each day
per_day = sql_df("""
    SELECT batch_date, decision, COUNT(*) AS batches
    FROM lab_quality_log
    GROUP BY batch_date, decision
    ORDER BY batch_date
""")
per_day["batch_date"] = pd.to_datetime(per_day["batch_date"]).dt.strftime("%b %d")

generate_and_run_chart(
    per_day,
    "a stacked bar chart with one bar per batch_date showing the number of batches by decision, "
    "stacked from the bottom in the order keep, fix, quarantine, with keep in #0ca30c, fix in #eda100, and quarantine in #d03b3b. "
    "Draw a thin white edge between the stacked segments, write the count inside each segment "
    "that is tall enough to hold it, and add a legend outside the bars",
    save_path="images/img6-decisions-per-day.png",
)
```

**Output:**

<img src="images\img6-decisions-per-day.png">

The stacked bars show the same trend as the table, one day at a time. The green keep segment shrinks from `41` batches on March 17 to `2` on March 23. Meanwhile, the red quarantine segment grows from `2` to `43`. The amber fix segment stays between `2` and `11` batches a day, since most fixes only fill missing voltage values.

#### Chart 2: Sensor Health Grid

```python
# Chart 2: one cell for every sensor on every day
grid = sql_df("""
    SELECT sensor_id, batch_date, decision
    FROM lab_quality_log
    WHERE sensor_id <= 54
    ORDER BY sensor_id, batch_date
""")
grid["batch_date"] = pd.to_datetime(grid["batch_date"]).dt.strftime("%b %d")

generate_and_run_chart(
    grid,
    "a grid with one row per sensor_id and one column per batch_date, where each cell is colored "
    "by decision, keep in #0ca30c, fix in #eda100, and quarantine in #d03b3b, and light gray #e6e6e6 when a sensor has no row for that day. "
    "Draw thin white lines between the cells, label every sensor_id on the y axis with sensor 1 at "
    "the top, put the dates on the x axis, add a legend for the three decisions, and use a tall "
    "figure of about (8, 12)",
    save_path="images/img7-sensor-health-grid.png",
)
```

**Output:**

<img src="images\img7-sensor-health-grid.png">

Each row in the grid is one sensor, so you can follow each sensor through the week. No sensor was kept or fixed after its first quarantine, so once a row turns red, it stays red. Sensors `16` and `17` are red from the first day and then stop reporting. Sensors `29` and `48` stay green all week, as Claude said in its first answer.

#### Chart 3: Where in the Lab the Sensors Failed

The dataset also includes the position of every sensor in the lab, in meters from the upper right corner of the room. The script below joins these positions with the day each sensor was first quarantined, which we read from the log with SQL. This shows us where the failures started.

```python
# Chart 3: sensor positions in the lab, colored by the day each sensor was first quarantined
locations = pd.read_csv("https://db.csail.mit.edu/labdata/mote_locs.txt", sep=r"\s+",
                        names=["sensor_id", "x", "y"])
first_quarantine = sql_df("""
    SELECT sensor_id, MIN(batch_date) AS first_quarantine
    FROM lab_quality_log
    WHERE decision = 'quarantine'
    GROUP BY sensor_id
""")
reported = sql_df("SELECT DISTINCT sensor_id FROM lab_quality_log")["sensor_id"]

floor = locations.merge(first_quarantine, on="sensor_id", how="left")
day = pd.to_datetime(floor["first_quarantine"]).dt.day
floor["status"] = pd.cut(day, [16, 18, 20, 21, 22, 23],
                         labels=["Mar 17-18", "Mar 19-20", "Mar 21", "Mar 22", "Mar 23"]).astype(str)
floor.loc[day.isna(), "status"] = "never quarantined"
floor.loc[~floor["sensor_id"].isin(reported), "status"] = "no data this week"
floor = floor.drop(columns="first_quarantine")

generate_and_run_chart(
    floor,
    "a floor plan of the lab titled Where the Sensors Failed in the Lab, with each sensor drawn at "
    "its x and y position in meters. The coordinates are measured from the upper right corner of "
    "the lab, so invert both axes to match the real layout and keep the aspect ratio equal. Color "
    "each sensor by status: Mar 17-18 #0d366b, Mar 19-20 #1c5cab, Mar 21 #2a78d6, Mar 22 #5598e7, "
    "Mar 23 #86b6ef, never quarantined #0ca30c, and no data this week as a hollow gray circle. Use "
    "large markers with a thin white edge. Label each marker with its sensor_id using ax.annotate "
    "with textcoords offset points and xytext (7, 7), in small dark gray text drawn above the "
    "markers, and put the legend outside the plot in the order listed",
    save_path="images/img8-lab-floor-map.png",
)
```

**Output:**

<img src="images\img8-lab-floor-map.png">

Three of the five sensors that failed first, `16`, `17`, and `19`, are close to each other near the right-hand wall of the lab. In contrast, seven of the ten sensors that lasted until March 23 are on the left side of the room. The chart does not explain why these sensors failed, but it shows the maintenance team where to start. The six hollow circles are sensors that sent no data during the week.

#### Chart 4: Raw and Clean Average Temperature

This chart shows how much the bad readings change the averages. The first query averages the temperature for each hour of the day over the clean readings only. The second query averages every reading the sensors sent, stored or quarantined. To do so, it stacks the two containers with `UNION ALL` inside a subquery.

```python
# Chart 4: average temperature by hour of day, clean readings vs every reading
clean_hourly = sql_df("""
    SELECT EXTRACT(HOUR, ts) AS hour, ROUND(AVG(temperature), 2) AS clean
    FROM lab_readings
    GROUP BY hour
    ORDER BY hour
""")
all_hourly = sql_df("""
    SELECT hour, ROUND(AVG(temperature), 2) AS all_readings
    FROM (SELECT EXTRACT(HOUR, ts) AS hour, temperature FROM lab_readings
          UNION ALL
          SELECT EXTRACT(HOUR, ts) AS hour, temperature FROM lab_quarantine) AS t
    GROUP BY hour
    ORDER BY hour
""")
hourly = clean_hourly.merge(all_hourly, on="hour")

generate_and_run_chart(
    hourly,
    "a line chart of the average temperature for each hour of the day from 0 to 23, with one "
    "line for clean in #2a78d6 and one for all_readings in #eb6834, a small marker on each point, "
    "a text label at the right end of each line, a legend, the y axis labeled Average "
    "temperature (°C), and the y axis starting at 0",
    save_path="images/img9-raw-vs-clean-temperature.png",
)
```

**Output:**

<img src="images\img9-raw-vs-clean-temperature.png">

The clean readings follow a normal office day, from `19.5` degrees at 6:00 to `24.7` degrees at 13:00. With the quarantined readings included, the average never drops below `31.72` degrees and reaches `42.59` degrees at 23:00. This is between `10.53` and `21.70` degrees too high at every hour. If you built a dashboard on the raw data, it would show the lab temperature above 40 degrees from 9:00 until midnight.

#### Chart 5: One Sensor Through the Week

The last chart follows a single sensor, sensor 24, through the week. The query averages its temperature for each hour, separately for the readings we stored and the readings we quarantined.

```python
# Chart 5: hourly average temperature of one sensor, split into stored and quarantined readings
SENSOR = 24
sensor_week = sql_df(f"""
    SELECT EXTRACT(DAY, ts) AS day, EXTRACT(HOUR, ts) AS hour, 'stored' AS status,
           ROUND(AVG(temperature), 2) AS avg_temp
    FROM lab_readings WHERE sensor_id = {SENSOR}
    GROUP BY day, hour
    UNION ALL
    SELECT EXTRACT(DAY, ts) AS day, EXTRACT(HOUR, ts) AS hour, 'quarantined' AS status,
           ROUND(AVG(temperature), 2) AS avg_temp
    FROM lab_quarantine WHERE sensor_id = {SENSOR}
    GROUP BY day, hour
""")
sensor_week["time"] = pd.to_datetime(dict(year=2004, month=3, day=sensor_week["day"],
                                          hour=sensor_week["hour"]))
sensor_week = sensor_week[["time", "status", "avg_temp"]].sort_values("time")

generate_and_run_chart(
    sensor_week,
    f"a scatter plot of the hourly average temperature of sensor {SENSOR} over time, colored by "
    "status with stored in #2a78d6 and quarantined in #d03b3b, a dashed gray horizontal line at "
    "40 C labeled valid limit, one x tick per day formatted as month and day, and a legend",
    save_path="images/img10-one-sensor-week.png",
)
```

**Output:**

<img src="images\img10-one-sensor-week.png">

Sensor 24 follows a normal office pattern from March 17 to March 20, and all of those readings are stored. On March 21, its temperature starts the day at about 21 degrees but keeps climbing. Claude quarantines this batch because of an evening rise of `+33.89` degrees. After that, the temperature goes above the 40-degree limit, and on March 23 the sensor gets stuck at `122.15` degrees. A range check would have removed only the `216` readings above 40 degrees on March 21. It would have stored the rest of the rising readings.

## Conclusion

In this tutorial, Claude checked IoT sensor data before GridDB Cloud stored it. We split a week of readings from the Intel Berkeley lab into 333 sensor-day batches and turned each batch into a short statistical profile. Claude then returned a structured keep, fix, or quarantine decision with a reason for each batch. This check caught failing sensors before their readings left the valid range. The clean readings, the quarantined readings, and the decision log went into three GridDB containers through the Web API. Finally, we used SQL over JDBC to compare the results, feed the log to a maintenance chatbot, and draw the charts.

You can extend this approach by running the check on each upload as it arrives from the gateway. You can also give Claude the results of each sensor from the previous days, so it can compare a batch with its own history. Another option is to send the maintenance summary to the team on a schedule. Since the quarantined readings are stored in GridDB, you can review them at any time instead of losing them.

The notebook, dataset, and charts from this tutorial are in the [GridDB Blogs GitHub repository](https://github.com/usmanmalik57/GridDB-Blogs/tree/main/Cleaning%20IoT%20Sensor%20Data%20with%20Claude%20and%20GridDB). Have a GridDB question? Ask it on Stack Overflow under the `griddb` tag, and our engineers will answer it.
