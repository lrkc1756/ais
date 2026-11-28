import pandas as pd

# Load data
df = pd.read_excel("morning.xlsx")

# Create timestamp
df["timestamp"] = pd.to_datetime(
    df[["Year", "Month", "Day", "Hour", "Minute", "Second"]]
)

# Keep useful columns
df_analysis = df[
    [
        "timestamp",
        "MMSI",
        "lat",
        "lon",
        "speed",
        "channel"
    ]
].copy()

# For position analysis, remove rows without coordinates
df_position = df_analysis.dropna(
    subset=["MMSI", "lat", "lon"]
).copy()

# Sort messages by vessel, then time
df_position = df_position.sort_values(
    ["MMSI", "timestamp"]
)

# Time since previous received position report
df_position["time_gap"] = (
    df_position.groupby("MMSI")["timestamp"]
    .diff()
    .dt.total_seconds()
)

print(df_position.head(20))