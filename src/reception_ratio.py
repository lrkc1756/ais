
import duckdb

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    MAX_INTERVAL_SEC,
    CLASS_A_LOW_SPEED,
    CLASS_A_LOW_SPEED_TURNING,
    CLASS_A_MEDIUM_SPEED,
    CLASS_A_HIGH_SPEED,
    CLASS_A_ANCHORED,
    TURNING_THRESHOLD
)


def calculate_reception_ratio():

    print("\nCalculating AIS reception ratios...")

    input_path = (
        PROCESSED_DIR
        / "features"
        / "ais_features.parquet"
    ).as_posix()

    output_dir = PROCESSED_DIR / "reception"
    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / "ais_reception.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    query = f"""
        COPY (

            WITH expected AS (

                SELECT
                    *,

                    -- Identify AIS class
                    CASE
                        WHEN msg_type IN (1, 2, 3)
                        THEN 'A'

                        WHEN msg_type IN (18, 19)
                        THEN 'B'

                    END AS ais_class,

                    -- Expected reporting interval
                    CASE

                        -- Class A: anchored or moored
                        WHEN msg_type IN (1, 2, 3)
                            AND previous_status IN (1, 5)
                            AND previous_speed <= 3
                        THEN {CLASS_A_ANCHORED}

                        -- Class A: low speed, turning
                        WHEN msg_type IN (1, 2, 3)
                            AND previous_speed <= 14
                            AND ABS(previous_rot) >= {TURNING_THRESHOLD}
                            AND ABS(previous_rot) < 127
                        THEN {CLASS_A_LOW_SPEED_TURNING}

                        -- Class A: low speed, not turning
                        WHEN msg_type IN (1, 2, 3)
                            AND previous_speed <= 14
                        THEN {CLASS_A_LOW_SPEED}

                        -- Class A: medium speed
                        WHEN msg_type IN (1, 2, 3)
                            AND previous_speed <= 23
                        THEN {CLASS_A_MEDIUM_SPEED}

                        -- Class A: high speed
                        WHEN msg_type IN (1, 2, 3)
                            AND previous_speed > 23
                        THEN {CLASS_A_HIGH_SPEED}

                        -- Class B: stationary
                        WHEN msg_type IN (18, 19)
                            AND previous_speed < 2
                        THEN 180.0

                        -- Class B: low speed
                        WHEN msg_type IN (18, 19)
                            AND previous_speed <= 14
                        THEN 30.0

                        -- Class B: medium speed
                        WHEN msg_type IN (18, 19)
                            AND previous_speed <= 23
                        THEN 15.0

                        -- Class B: high speed
                        WHEN msg_type IN (18, 19)
                            AND previous_speed > 23
                        THEN 5.0

                        ELSE NULL

                    END AS expected_interval_sec

                FROM read_parquet('{input_path}')

                WHERE interval_sec > 0
                    AND interval_sec <= {MAX_INTERVAL_SEC}
                    AND previous_speed >= 0
                    AND previous_speed < 102.3

            ),

            estimated AS (

                SELECT
                    *,

                    -- Estimated number of transmissions
                    GREATEST(
                        1,
                        ROUND(
                            interval_sec
                            / expected_interval_sec
                        )
                    ) AS expected_messages,

                    -- Excess reporting interval
                    GREATEST(
                        0,
                        interval_sec
                        - expected_interval_sec
                    ) AS excess_interval_sec

                FROM expected

                WHERE expected_interval_sec IS NOT NULL

            )

            SELECT
                *,

                1 AS received_messages,

                expected_messages - 1
                    AS estimated_missing_messages,

                1.0 / expected_messages
                    AS reception_ratio,

                1.0 - (1.0 / expected_messages)
                    AS loss_rate,

                CASE
                    WHEN expected_messages > 1
                    THEN 1
                    ELSE 0
                END AS is_anomaly

            FROM estimated

        ) TO '{output_path}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con.execute(query)

    # Overall reception statistics
    summary = con.execute(f"""
        SELECT

            COUNT(*) AS analyzed_intervals,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            SUM(received_messages)
                AS received_messages,

            SUM(expected_messages)
                AS expected_messages,

            SUM(estimated_missing_messages)
                AS estimated_missing_messages,

            ROUND(
                100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0),
                2
            ) AS reception_percent,

            ROUND(
                100.0 * SUM(estimated_missing_messages)
                / NULLIF(SUM(expected_messages), 0),
                2
            ) AS loss_percent,

            ROUND(
                AVG(interval_sec),
                2
            ) AS mean_interval_sec,

            ROUND(
                AVG(excess_interval_sec),
                2
            ) AS mean_excess_interval_sec

        FROM read_parquet('{output_path}')

    """).df()

    print("\nReception summary:")
    print(summary.to_string(index=False))

    summary.to_csv(
        TABLES_DIR / "reception_summary.csv",
        index=False
    )

    print(f"\nSaved to: {output_path}")

    con.close()

    print("\nReception analysis complete!")
