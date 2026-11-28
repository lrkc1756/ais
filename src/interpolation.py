
import duckdb

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    GRID_SIZE_DEG,
    MAX_SPEED_KNOTS
)


def interpolate_missing_messages():

    print("\nInterpolating missing AIS messages...")

    input_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    output_dir = PROCESSED_DIR / "interpolation"
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / "missing_messages.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    # Maximum gap allowed for spatial interpolation
    max_interpolation_gap = 300

    # ==========================================
    # 1. Generate estimated missing positions
    # ==========================================

    query = f"""
        COPY (

            WITH candidates AS (

                SELECT
                    *,

                    2 * 3440.065 * ASIN(
                        SQRT(
                            LEAST(
                                1.0,

                                POWER(
                                    SIN(
                                        RADIANS(
                                            lat - previous_lat
                                        ) / 2
                                    ),
                                    2
                                )

                                +

                                COS(RADIANS(previous_lat))
                                * COS(RADIANS(lat))

                                * POWER(
                                    SIN(
                                        RADIANS(
                                            lon - previous_lon
                                        ) / 2
                                    ),
                                    2
                                )
                            )
                        )
                    ) AS displacement_nm

                FROM read_parquet('{input_path}')

                WHERE estimated_missing_messages > 0

                    AND interval_sec > 0
                    AND interval_sec <= {max_interpolation_gap}

                    AND previous_lat BETWEEN -90 AND 90
                    AND previous_lon BETWEEN -180 AND 180

                    AND lat BETWEEN -90 AND 90
                    AND lon BETWEEN -180 AND 180

            ),

            valid_gaps AS (

                SELECT
                    *,

                    displacement_nm
                    / (interval_sec / 3600.0)
                        AS implied_speed_knots

                FROM candidates

                WHERE displacement_nm
                    / (interval_sec / 3600.0)
                    <= {MAX_SPEED_KNOTS}

            ),

            expanded AS (

                SELECT
                    v.*,

                    missing_index,

                    missing_index * 1.0
                    / (estimated_missing_messages + 1)
                        AS fraction

                FROM valid_gaps v

                CROSS JOIN LATERAL range(
                    1,

                    CAST(
                        estimated_missing_messages
                        AS BIGINT
                    ) + 1

                ) AS r(missing_index)

            ),

            interpolated AS (

                SELECT

                    mmsi,
                    ais_class,
                    msg_type,

                    previous_timestamp
                        AS gap_start,

                    timestamp
                        AS gap_end,

                    previous_timestamp
                        + (
                            fraction * interval_sec
                        ) * INTERVAL '1 second'
                        AS estimated_timestamp,

                    previous_lat
                        + fraction * (
                            lat - previous_lat
                        ) AS estimated_lat,

                    previous_lon
                        + fraction * (
                            lon - previous_lon
                        ) AS estimated_lon,

                    interval_sec,

                    expected_interval_sec,

                    estimated_missing_messages
                        AS missing_in_gap,

                    missing_index,

                    displacement_nm,

                    implied_speed_knots,

                    fraction,

                    1 AS estimated_missing

                FROM expanded

            )

            SELECT
                *,

                FLOOR(
                    estimated_lat / {GRID_SIZE_DEG}
                ) * {GRID_SIZE_DEG}
                    AS grid_lat,

                FLOOR(
                    estimated_lon / {GRID_SIZE_DEG}
                ) * {GRID_SIZE_DEG}
                    AS grid_lon

            FROM interpolated

        ) TO '{output_path}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con.execute(query)

    # ==========================================
    # 2. Interpolation summary
    # ==========================================

    summary = con.execute(f"""
        SELECT

            COUNT(*) AS interpolated_messages,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            MIN(estimated_timestamp)
                AS start_time,

            MAX(estimated_timestamp)
                AS end_time,

            ROUND(
                AVG(interval_sec), 2
            ) AS mean_source_gap_sec,

            ROUND(
                AVG(displacement_nm), 4
            ) AS mean_displacement_nm,

            ROUND(
                AVG(implied_speed_knots), 2
            ) AS mean_implied_speed

        FROM read_parquet('{output_path}')

    """).df()

    # ==========================================
    # 3. Calculate interpolation coverage
    # ==========================================

    coverage = con.execute(f"""
        WITH original AS (

            SELECT

                SUM(estimated_missing_messages)
                    AS total_estimated_missing

            FROM read_parquet('{input_path}')

        ),

        interpolated AS (

            SELECT

                COUNT(*) AS interpolated_missing

            FROM read_parquet('{output_path}')

        )

        SELECT

            total_estimated_missing,

            interpolated_missing,

            total_estimated_missing
                - interpolated_missing
                AS not_interpolated,

            ROUND(
                100.0 * interpolated_missing
                / NULLIF(total_estimated_missing, 0),
                2
            ) AS interpolation_coverage_percent

        FROM original
        CROSS JOIN interpolated

    """).df()

    print("\nInterpolation summary:")
    print(summary.to_string(index=False))

    print("\nInterpolation coverage:")
    print(coverage.to_string(index=False))

    summary.to_csv(
        TABLES_DIR / "interpolation_summary.csv",
        index=False
    )

    coverage.to_csv(
        TABLES_DIR / "interpolation_coverage.csv",
        index=False
    )

    print(f"\nSaved to: {output_path}")

    con.close()

    print("\nTrajectory interpolation complete!")
