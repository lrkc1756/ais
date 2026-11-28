
import duckdb
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    MAX_SPEED_KNOTS,
    MAX_DISTANCE_NM,
    MAX_INTERVAL_SEC,
    MIN_BIN_OBSERVATIONS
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
    # 1. Message interval distribution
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
    plt.ylabel("Number of intervals (log scale)")
    plt.title("Distribution of AIS Message Intervals")
    plt.yscale("log")
    plt.xlim(0, MAX_INTERVAL_SEC)

    for seconds in [180, 360, 540]:

        plt.axvline(
            seconds,
            color="darkred",
            linestyle="--",
            alpha=0.6,
            label=f"{seconds} seconds"
        )

    plt.legend()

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
    plt.ylabel("Number of intervals (log scale)")
    plt.title("Distribution of Excess AIS Reporting Intervals")
    plt.yscale("log")

    save_figure("02_excess_interval_distribution.png")

    # ==========================================
    # 3. Overall reception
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
    # 4. Statistics by distance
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
            AND distance_bin_nm <= {MAX_DISTANCE_NM}

        GROUP BY distance_bin_nm

        HAVING COUNT(*) >= {MIN_BIN_OBSERVATIONS}

        ORDER BY distance_bin_nm
    """).df()

    distance.to_csv(
        TABLES_DIR / "statistics_by_distance.csv",
        index=False
    )

    # Full-range reception by distance

    plt.figure()

    plt.scatter(
        distance["distance_bin_nm"],
        distance["reception_percent"],
        s=20,
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Estimated reception (%)")
    plt.title("AIS Reception Ratio by Distance")
    plt.ylim(0, 105)
    plt.xlim(0, MAX_DISTANCE_NM)

    save_figure("04_reception_by_distance.png")

    # Expected and received messages by distance

    plt.figure()

    plt.scatter(
        distance["distance_bin_nm"],
        distance["expected"],
        label="Expected messages",
        color="darkorange",
        s=15
    )

    plt.scatter(
        distance["distance_bin_nm"],
        distance["received"],
        label="Received messages",
        color="steelblue",
        s=15
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Message count (log scale)")
    plt.title("Expected and Received Messages by Distance")
    plt.yscale("log")
    plt.xlim(0, MAX_DISTANCE_NM)
    plt.legend()

    save_figure("05_expected_received_by_distance.png")

    # Excess reporting interval by distance

    plt.figure()

    plt.scatter(
        distance["distance_bin_nm"],
        distance["mean_excess"],
        label="Mean",
        color="indianred",
        s=20
    )

    plt.scatter(
        distance["distance_bin_nm"],
        distance["median_excess"],
        label="Median",
        color="steelblue",
        s=20
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Excess reporting interval (seconds)")
    plt.title("Excess AIS Reporting Interval by Distance")
    plt.xlim(0, MAX_DISTANCE_NM)
    plt.legend()

    save_figure("06_excess_interval_by_distance.png")

    # ==========================================
    # 5. Reception by vessel speed
    # ==========================================

    speed = con.execute(f"""
        SELECT
            FLOOR(previous_speed) AS speed_bin,

            COUNT(*) AS observations,

            COUNT(DISTINCT mmsi) AS unique_vessels,

            SUM(received_messages) AS received,

            SUM(expected_messages) AS expected,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent

        FROM read_parquet('{input_path}')

        WHERE previous_speed >= 0
            AND previous_speed <= {MAX_SPEED_KNOTS}

        GROUP BY 1

        HAVING COUNT(*) >= {MIN_BIN_OBSERVATIONS}

        ORDER BY 1
    """).df()

    speed.to_csv(
        TABLES_DIR / "statistics_by_speed.csv",
        index=False
    )

    plt.figure()

    plt.scatter(
        speed["speed_bin"],
        speed["reception_percent"],
        s=30,
        color="seagreen"
    )

    plt.xlabel("Vessel speed (knots)")
    plt.ylabel("Estimated reception (%)")
    plt.title("AIS Reception Ratio by Vessel Speed")
    plt.ylim(0, 105)
    plt.xlim(0, MAX_SPEED_KNOTS + 0.5)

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
    # 7. Short message intervals (0-60 seconds)
    # ==========================================

    short_intervals = intervals[
        intervals["interval_seconds"] <= 60
    ]

    plt.figure()

    plt.bar(
        short_intervals["interval_seconds"],
        short_intervals["frequency"],
        width=0.8,
        color="steelblue"
    )

    plt.xlabel("Observed message interval (seconds)")
    plt.ylabel("Number of intervals")
    plt.title("AIS Message Intervals: First 60 Seconds")
    plt.xlim(0, 61)

    plt.gca().yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    save_figure("09_short_interval_distribution.png")

    # ==========================================
    # 8. Message intervals by AIS class
    # ==========================================

    class_intervals = con.execute(f"""
        SELECT
            ais_class,
            FLOOR(interval_sec) AS interval_seconds,
            COUNT(*) AS frequency

        FROM read_parquet('{input_path}')

        GROUP BY 1, 2
        ORDER BY 1, 2
    """).df()

    class_intervals.to_csv(
        TABLES_DIR / "interval_distribution_by_class.csv",
        index=False
    )

    for ais_class, color in [
        ("A", "steelblue"),
        ("B", "darkorange")
    ]:

        subset = class_intervals[
            class_intervals["ais_class"] == ais_class
        ]

        if subset.empty:
            continue

        plt.figure()

        plt.bar(
            subset["interval_seconds"],
            subset["frequency"],
            width=1,
            color=color
        )

        plt.xlabel("Observed message interval (seconds)")
        plt.ylabel("Number of intervals (log scale)")
        plt.title(
            f"Class {ais_class} AIS Message Intervals"
        )

        plt.yscale("log")
        plt.xlim(0, MAX_INTERVAL_SEC)

        save_figure(
            f"10_class_{ais_class}_interval_distribution.png"
        )

    # ==========================================
    # 9. Close-up distance analysis (0-30 NM)
    # ==========================================

    near_distance = distance[
        distance["distance_bin_nm"] < 30
    ]

    plt.figure()

    plt.scatter(
        near_distance["distance_bin_nm"],
        near_distance["reception_percent"],
        s=35,
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Estimated reception (%)")
    plt.title("AIS Reception within 30 Nautical Miles")
    plt.ylim(0, 105)
    plt.xlim(-0.5, 30)
    plt.xticks(range(0, 31, 2))

    save_figure("11_reception_by_distance_closeup.png")

    # ==========================================
    # 10. Observation count by vessel speed
    # ==========================================

    plt.figure()

    plt.bar(
        speed["speed_bin"],
        speed["observations"],
        width=0.8,
        color="seagreen"
    )

    plt.xlabel("Vessel speed (knots)")
    plt.ylabel("Number of intervals (log scale)")
    plt.title("AIS Observations by Vessel Speed")
    plt.yscale("log")
    plt.xlim(-0.5, MAX_SPEED_KNOTS + 0.5)

    save_figure("12_observations_by_speed.png")

    # ==========================================
    # 11. Observation count by distance
    # ==========================================

    plt.figure()

    plt.bar(
        distance["distance_bin_nm"],
        distance["observations"],
        width=0.8,
        color="steelblue"
    )

    plt.xlabel("Distance from receiver (nautical miles)")
    plt.ylabel("Number of intervals (log scale)")
    plt.title("AIS Observations by Distance")
    plt.yscale("log")
    plt.xlim(0, MAX_DISTANCE_NM)

    save_figure("13_observations_by_distance.png")

    # ==========================================
    # Print summaries
    # ==========================================

    print("\nStatistics by AIS class:")
    print(classes.to_string(index=False))

    print("\nStatistics by distance:")
    print(distance.head(10).to_string(index=False))

    print("\nStatistics by speed:")
    print(speed.to_string(index=False))

    con.close()

    print("\nStatistical analysis complete!")
