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
