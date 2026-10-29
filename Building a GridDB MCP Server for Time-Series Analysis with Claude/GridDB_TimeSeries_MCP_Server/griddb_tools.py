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
