
import duckdb

from config import (
    PROCESSED_DIR,
    NUM_SECTORS,
    GRID_SIZE_DEG
)


def extract_features():

    print("\nExtracting AIS features...")

    input_pattern = (
        PROCESSED_DIR / "*.parquet"
    ).as_posix()

    output_dir = PROCESSED_DIR / "features"
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / "ais_features.parquet"
    ).as_posix()

    con = duckdb.connect()

    # Limit memory usage
    con.execute("SET memory_limit = '4GB'")

    sector_width = 360 / NUM_SECTORS

    query = f"""
        COPY (

            WITH clean AS (

                SELECT DISTINCT *
                FROM read_parquet('{input_pattern}')

            ),

            intervals AS (

                SELECT
                    *,

                    LAG(timestamp) OVER w
                        AS previous_timestamp,

                    LAG(lat) OVER w
                        AS previous_lat,

                    LAG(lon) OVER w
                        AS previous_lon,

                    LAG(speed) OVER w
                        AS previous_speed,

                    LAG(rot) OVER w
                        AS previous_rot,

                    LAG(status) OVER w
                        AS previous_status

                FROM clean

                WINDOW w AS (
                    PARTITION BY mmsi
                    ORDER BY timestamp
                )

            )

            SELECT
                *,

                EPOCH(
                    timestamp - previous_timestamp
                ) AS interval_sec,

                FLOOR(distance_nm)
                    AS distance_bin_nm,

                FLOOR(
                    ((bearing % 360 + 360) % 360)
                    / {sector_width}
                ) AS direction_sector,

                FLOOR(lat / {GRID_SIZE_DEG})
                    * {GRID_SIZE_DEG} AS grid_lat,

                FLOOR(lon / {GRID_SIZE_DEG})
                    * {GRID_SIZE_DEG} AS grid_lon

            FROM intervals

        ) TO '{output_path}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con.execute(query)

    summary = con.execute(f"""
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT mmsi) AS unique_vessels,
            MIN(timestamp) AS start_time,
            MAX(timestamp) AS end_time,
            AVG(interval_sec) AS mean_interval,
            MEDIAN(interval_sec) AS median_interval
        FROM read_parquet('{output_path}')
    """).df()

    print("\nFeature extraction summary:")
    print(summary.to_string(index=False))

    print(f"\nSaved to: {output_path}")

    con.close()

    print("\nFeature extraction complete!")
