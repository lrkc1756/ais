
import duckdb
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    RECEIVER_LAT,
    RECEIVER_LON
)


def generate_quality_analysis():

    print("\nGenerating data quality audit...")

    path = (
        PROCESSED_DIR
        / "features"
        / "ais_features.parquet"
    ).as_posix()

    con = duckdb.connect()

    con.execute("SET memory_limit = '4GB'")

    con.execute(f"""
        CREATE VIEW ais AS
        SELECT *
        FROM read_parquet('{path}')
    """)

    # ==========================================
    # 1. Data quality summary
    # ==========================================

    quality = con.execute("""
        SELECT
            COUNT(*) AS total_records,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            COUNT(*) FILTER (
                WHERE previous_timestamp IS NULL
            ) AS first_observations,

            COUNT(*) FILTER (
                WHERE interval_sec = 0
            ) AS zero_intervals,

            COUNT(*) FILTER (
                WHERE interval_sec < 0
            ) AS negative_intervals,

            COUNT(*) FILTER (
                WHERE interval_sec > 600
            ) AS long_intervals,

            COUNT(*) FILTER (
                WHERE speed > 40
                AND speed < 102.3
            ) AS unusually_high_speed,

            COUNT(*) FILTER (
                WHERE speed >= 102.3
                OR speed < 0
                OR speed IS NULL
            ) AS invalid_or_unavailable_speed,

            COUNT(*) FILTER (
                WHERE distance_nm > 200
            ) AS distance_over_200_nm,

            COUNT(*) FILTER (
                WHERE distance_nm > 500
            ) AS distance_over_500_nm,

            COUNT(*) FILTER (
                WHERE distance_nm IS NULL
                OR distance_nm < 0
            ) AS invalid_distance,

            COUNT(*) FILTER (
                WHERE lat = 0 AND lon = 0
            ) AS zero_coordinates,

            COUNT(*) FILTER (
                WHERE bearing < 0
                OR bearing > 360
                OR bearing IS NULL
            ) AS invalid_bearing

        FROM ais
    """).df()

    total = quality["total_records"].iloc[0]

    summary = quality.T.reset_index()

    summary.columns = ["metric", "count"]

    summary["percent_of_records"] = (
        100 * summary["count"] / total
    )

    summary.loc[
        summary["metric"] == "unique_vessels",
        "percent_of_records"
    ] = float("nan")

    summary.to_csv(
        TABLES_DIR / "data_quality_summary.csv",
        index=False
    )

    print("\nData quality summary:")

    print(
        summary.round(4).to_string(index=False)
    )

    # ==========================================
    # 2. Daily data availability
    # ==========================================

    daily = con.execute("""
        SELECT
            CAST(timestamp AS DATE) AS date,

            COUNT(*) AS messages,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            COUNT(
                DISTINCT DATE_TRUNC(
                    'hour', timestamp
                )
            ) AS available_hours,

            COUNT(*) FILTER (
                WHERE interval_sec > 600
            ) AS long_intervals,

            COUNT(*) FILTER (
                WHERE interval_sec = 0
            ) AS zero_intervals

        FROM ais

        GROUP BY date
        ORDER BY date
    """).df()

    daily["date"] = pd.to_datetime(daily["date"])

    daily = (
        daily.set_index("date")
        .reindex(
            pd.date_range(
                "2026-04-01",
                "2026-04-30",
                freq="D"
            ),
            fill_value=0
        )
        .rename_axis("date")
        .reset_index()
    )

    daily.to_csv(
        TABLES_DIR / "daily_data_quality.csv",
        index=False
    )

    print("\nDaily data availability:")

    print(daily.to_string(index=False))

    # ==========================================
    # 3. Distance consistency
    # ==========================================

    distance = con.execute(f"""
        WITH calculated AS (

            SELECT
                distance_nm,

                2 * 3440.065 * ASIN(
                    SQRT(
                        LEAST(
                            1.0,

                            POWER(
                                SIN(
                                    RADIANS(
                                        lat - {RECEIVER_LAT}
                                    ) / 2
                                ),
                                2
                            )

                            +

                            COS(RADIANS(lat))
                            * COS(
                                RADIANS({RECEIVER_LAT})
                            )
                            * POWER(
                                SIN(
                                    RADIANS(
                                        lon - {RECEIVER_LON}
                                    ) / 2
                                ),
                                2
                            )
                        )
                    )
                ) AS calculated_distance_nm

            FROM ais

            WHERE lat BETWEEN -90 AND 90
              AND lon BETWEEN -180 AND 180
              AND distance_nm >= 0
        )

        SELECT
            COUNT(*) AS observations,

            AVG(
                ABS(
                    distance_nm
                    - calculated_distance_nm
                )
            ) AS mean_absolute_error_nm,

            MEDIAN(
                ABS(
                    distance_nm
                    - calculated_distance_nm
                )
            ) AS median_absolute_error_nm,

            QUANTILE_CONT(
                ABS(
                    distance_nm
                    - calculated_distance_nm
                ),
                0.95
            ) AS p95_absolute_error_nm,

            CORR(
                distance_nm,
                calculated_distance_nm
            ) AS correlation,

            COUNT(*) FILTER (
                WHERE ABS(
                    distance_nm
                    - calculated_distance_nm
                ) > 5
            ) AS discrepancies_over_5_nm

        FROM calculated
    """).df()

    distance.to_csv(
        TABLES_DIR
        / "distance_validation.csv",
        index=False
    )

    print("\nDistance validation:")

    print(
        distance.round(4).to_string(index=False)
    )

    # ==========================================
    # 4. Reception analysis retention
    # ==========================================

    reception_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    retained = con.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{reception_path}')
    """).fetchone()[0]

    retention = pd.DataFrame({
        "category": [
            "Retained for reception analysis",
            "Excluded from reception analysis"
        ],
        "records": [
            retained,
            total - retained
        ]
    })

    retention["percent"] = (
        100 * retention["records"] / total
    )

    retention.to_csv(
        TABLES_DIR / "analysis_retention.csv",
        index=False
    )

    print("\nAnalysis retention:")

    print(
        retention.round(3).to_string(index=False)
    )

    # ==========================================
    # 5. Daily message volume
    # ==========================================

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        daily["date"],
        daily["messages"],
        color="steelblue"
    )

    ax.set_title(
        "Daily AIS Message Volume - April 2026"
    )

    ax.set_ylabel("Number of AIS records")
    ax.set_xlabel("Date")

    fig.autofmt_xdate()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "41_daily_message_volume.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # 6. Daily hourly availability
    # ==========================================

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.bar(
        daily["date"],
        daily["available_hours"],
        color="seagreen"
    )

    ax.axhline(
        24,
        color="black",
        linestyle="--",
        label="Complete daily coverage"
    )

    ax.set_ylim(0, 26)

    ax.set_title(
        "Daily AIS Temporal Coverage"
    )

    ax.set_ylabel("Hours containing AIS data")
    ax.set_xlabel("Date")

    ax.legend()

    fig.autofmt_xdate()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "42_daily_availability.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # 7. Analysis retention
    # ==========================================

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.pie(
        retention["records"],
        labels=retention["category"],
        autopct="%1.1f%%",
        colors=["seagreen", "lightgray"],
        startangle=90
    )

    ax.set_title(
        "AIS Records Retained for Reception Analysis"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "43_analysis_retention.png",
        dpi=300
    )

    plt.close()

    con.close()

    print("\nSaved: 41_daily_message_volume.png")
    print("Saved: 42_daily_availability.png")
    print("Saved: 43_analysis_retention.png")

    print("\nData quality analysis complete!")
