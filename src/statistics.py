
import duckdb
import numpy as np
import matplotlib.pyplot as plt

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR
)


def generate_statistics():

    print("\nGenerating statistical analysis...")

    input_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    # Visualization settings
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (11, 6)
    plt.rcParams["font.size"] = 11

    def save_figure(filename):

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {filename}")

    # ==========================================
    # 1. Observed message interval distribution
    # ==========================================

    intervals = con.execute(f"""
        SELECT
            FLOOR(interval_sec) AS interval_seconds,
            COUNT(*) AS frequency

        FROM read_parquet('{input_path}')

        GROUP BY 1
        ORDER BY 1
    """).df()

    intervals.to_csv(
        TABLES_DIR / "interval_distribution.csv",
        index=False
    )

    plt.figure()

    plt.bar(
        intervals["interval_seconds"],
        intervals["frequency"],
        width=1,
        color="steelblue"
    )

    plt.xlabel("Observed message interval (seconds)")
    plt.ylabel("Frequency (log scale)")
    plt.title("Distribution of AIS Message Intervals")
    plt.yscale("log")

    save_figure("01_message_interval_distribution.png")

    # ==========================================
    # 2. Excess reporting interval distribution
    # ==========================================

    excess = con.execute(f"""
        SELECT
            FLOOR(excess_interval_sec) AS excess_seconds,
            COUNT(*) AS frequency

        FROM read_parquet('{input_path}')

        GROUP BY 1
        ORDER BY 1
    """).df()

    excess.to_csv(
        TABLES_DIR / "excess_interval_distribution.csv",
        index=False
    )

    plt.figure()

    plt.bar(
        excess["excess_seconds"],
        excess["frequency"],
        width=1,
        color="darkorange"
    )

    plt.xlabel("Excess reporting interval (seconds)")
    plt.ylabel("Frequency (log scale)")
    plt.title("Distribution of Excess AIS Reporting Intervals")
    plt.yscale("log")

    save_figure("02_excess_interval_distribution.png")

    # ==========================================
    # 3. Received vs. estimated missing messages
    # ==========================================

    overall = con.execute(f"""
        SELECT
            SUM(received_messages) AS received,
            SUM(estimated_missing_messages) AS missing

        FROM read_parquet('{input_path}')
    """).df()

    received = overall["received"].iloc[0]
    missing = overall["missing"].iloc[0]

    plt.figure(figsize=(7, 7))

    plt.pie(
        [received, missing],
        labels=["Received", "Estimated missing"],
        colors=["seagreen", "indianred"],
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Estimated Overall AIS Reception")

    save_figure("03_overall_reception.png")

    # ==========================================
    # 4. Statistics by nautical mile
    # ==========================================

    distance = con.execute(f"""
        SELECT
            distance_bin_nm,

            COUNT(*) AS observations,

            COUNT(DISTINCT mmsi) AS unique_vessels,

            SUM(received_messages) AS received,

            SUM(expected_messages) AS expected,

            SUM(estimated_missing_messages) AS missing,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent,

            AVG(interval_sec) AS mean_interval,

            MEDIAN(interval_sec) AS median_interval,

            AVG(excess_interval_sec) AS mean_excess,

            MEDIAN(excess_interval_sec) AS median_excess

        FROM read_parquet('{input_path}')

        WHERE distance_bin_nm >= 0

        GROUP BY distance_bin_nm

        HAVING COUNT(*) >= 100

        ORDER BY distance_bin_nm
    """).df()

    distance.to_csv(
        TABLES_DIR / "statistics_by_distance.csv",
        index=False
    )

    # Reception ratio by distance

    plt.figure()

    plt.plot(
        distance["distance_bin_nm"],
        distance["reception_percent"],
        marker=".",
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Estimated reception (%)")
    plt.title("AIS Reception Ratio by Distance")
    plt.ylim(0, 105)

    save_figure("04_reception_by_distance.png")

    # Expected and received messages by distance

    plt.figure()

    plt.plot(
        distance["distance_bin_nm"],
        distance["expected"],
        label="Expected messages",
        color="darkorange"
    )

    plt.plot(
        distance["distance_bin_nm"],
        distance["received"],
        label="Received messages",
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Message count (log scale)")
    plt.title("Expected and Received Messages by Distance")
    plt.yscale("log")
    plt.legend()

    save_figure("05_expected_received_by_distance.png")

    # Excess reporting interval by distance

    plt.figure()

    plt.plot(
        distance["distance_bin_nm"],
        distance["mean_excess"],
        label="Mean",
        color="indianred"
    )

    plt.plot(
        distance["distance_bin_nm"],
        distance["median_excess"],
        label="Median",
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Excess reporting interval (seconds)")
    plt.title("Excess AIS Reporting Interval by Distance")
    plt.legend()

    save_figure("06_excess_interval_by_distance.png")

    # ==========================================
    # 5. Reception ratio by vessel speed
    # ==========================================

    speed = con.execute(f"""
        SELECT
            FLOOR(previous_speed) AS speed_bin,

            COUNT(*) AS observations,

            SUM(received_messages) AS received,

            SUM(expected_messages) AS expected,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent

        FROM read_parquet('{input_path}')

        WHERE previous_speed >= 0
            AND previous_speed < 102.3

        GROUP BY 1

        HAVING COUNT(*) >= 100

        ORDER BY 1
    """).df()

    speed.to_csv(
        TABLES_DIR / "statistics_by_speed.csv",
        index=False
    )

    plt.figure()

    plt.plot(
        speed["speed_bin"],
        speed["reception_percent"],
        marker="o",
        markersize=3,
        color="seagreen"
    )

    plt.xlabel("Vessel speed (knots)")
    plt.ylabel("Estimated reception (%)")
    plt.title("AIS Reception Ratio by Vessel Speed")
    plt.ylim(0, 105)

    save_figure("07_reception_by_speed.png")

    # ==========================================
    # 6. Class A vs. Class B
    # ==========================================

    classes = con.execute(f"""
        SELECT
            ais_class,

            COUNT(*) AS observations,

            COUNT(DISTINCT mmsi) AS unique_vessels,

            SUM(received_messages) AS received,

            SUM(expected_messages) AS expected,

            SUM(estimated_missing_messages) AS missing,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent,

            AVG(excess_interval_sec) AS mean_excess

        FROM read_parquet('{input_path}')

        GROUP BY ais_class

        ORDER BY ais_class
    """).df()

    classes.to_csv(
        TABLES_DIR / "statistics_by_class.csv",
        index=False
    )

    plt.figure(figsize=(7, 6))

    bars = plt.bar(
        classes["ais_class"],
        classes["reception_percent"],
        color=["steelblue", "darkorange"]
    )

    plt.bar_label(
        bars,
        fmt="%.1f%%",
        padding=4
    )

    plt.xlabel("AIS equipment class")
    plt.ylabel("Estimated reception (%)")
    plt.title("Class A vs. Class B AIS Reception")
    plt.ylim(0, 110)

    save_figure("08_reception_by_class.png")

    # ==========================================
    # Print summaries
    # ==========================================

    print("\nStatistics by AIS class:")
    print(classes.to_string(index=False))

    print("\nStatistics by distance:")
    print(distance.head(10).to_string(index=False))

    con.close()

    print("\nStatistical analysis complete!")
