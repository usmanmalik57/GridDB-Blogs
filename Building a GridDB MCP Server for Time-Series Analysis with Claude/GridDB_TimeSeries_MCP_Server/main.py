from fastmcp import FastMCP
from griddb_tools import (
    list_turbines,
    energy_summary,
    downsample,
    moving_average,
    compare_periods,
    get_stop_events,
)

mcp = FastMCP(
    name="GridDB Time Series MCP Server",
    instructions="Tools for analyzing the 2022 SCADA readings of the six Kelmarsh wind turbines "
                 "stored in GridDB Cloud. Readings are every 10 minutes and all times are UTC.",
)

# Register imported functions as tools
mcp.tool()(list_turbines)
mcp.tool()(energy_summary)
mcp.tool()(downsample)
mcp.tool()(moving_average)
mcp.tool()(compare_periods)
mcp.tool()(get_stop_events)

if __name__ == "__main__":
    mcp.run()
