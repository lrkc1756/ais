import pandas as pd

from config import AIS_DIR, PROCESSED_DIR


COLUMNS = [
    "Year", "Month", "Day",
    "Hour", "Minute", "Second",
    "mmsi", "msg_type", "channel",
    "lat", "lon", "speed",
    "course", "heading", "ROT",
    "status", "bearing",
    "distance in nautical miles"
]

DYNAMIC_TYPES = [1, 2, 3, 18, 19]


def preprocess_file(file_path):

    print(f"\nProcessing: {file_path.name}")

    # 1. Read Excel file
    df = pd.read_excel(
        file_path,
        engine="calamine",
        usecols=COLUMNS
    )

    original_count = len(df)

    print(f"Original records: {original_count:,}")

    # 2. Standardize column names
    df.columns = df.columns.str.lower()

    df = df.rename(columns={
        "distance in nautical miles": "distance_nm"
    })

    # 3. Create timestamp
    time_columns = [
        "year", "month", "day",
        "hour", "minute", "second"
    ]

    df["timestamp"] = pd.to_datetime(
        df[time_columns],
        errors="coerce"
    )

    df = df.drop(columns=time_columns)

    # 4. Convert numeric columns
    numeric_columns = [
        "mmsi", "msg_type", "lat", "lon",
        "speed", "course", "heading",
        "rot", "status", "bearing", "distance_nm"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # 5. Keep dynamic AIS messages
    df = df[df["msg_type"].isin(DYNAMIC_TYPES)]

    # 6. Remove missing essential values
    df = df.dropna(subset=[
        "timestamp", "mmsi", "lat", "lon"
    ])

    # 7. Remove invalid coordinates
    df = df[
        df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
    ]

    # 8. Remove duplicate records
    df = df.drop_duplicates()

    # 9. Sort chronologically by vessel
    df = df.sort_values(["mmsi", "timestamp"])

    # 10. Save as Parquet
    output_path = PROCESSED_DIR / (
        file_path.stem + ".parquet"
    )

    df.to_parquet(
        output_path,
        index=False,
        compression="snappy"
    )

    print(f"Cleaned records: {len(df):,}")
    print(f"Removed records: {original_count - len(df):,}")
    print(f"Saved to: {output_path}")

    return df


def preprocess_all(test_only=False):

    files = sorted(AIS_DIR.rglob("*.xlsx"))

    files = [
        f for f in files
        if not f.name.startswith("~$")
    ]

    print(f"Found {len(files)} Excel files")

    if not files:
        print("No Excel files found!")
        return

    if test_only:
        files = files[:1]

    for i, file_path in enumerate(files, start=1):

        print(f"\nFile {i}/{len(files)}")

        output_path = PROCESSED_DIR / (
            file_path.stem + ".parquet"
        )

        if output_path.exists():
            print("Already processed. Skipping.")
            continue

        preprocess_file(file_path)

    print("\nPreprocessing complete!")