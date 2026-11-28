
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import (
    WEATHER_DIR,
    PROCESSED_DIR,
    TABLES_DIR,
    FIGURES_DIR
)


# Set to 8 if AIS timestamps are UTC.
# Set to 0 if AIS timestamps are Taiwan local time.
AIS_TIME_OFFSET_HOURS = 0

MAX_DISTANCE_NM = 200
MAX_SPEED_KNOTS = 40
LONG_DISTANCE_NM = 50


def preprocess_weather():

    print("\nPreprocessing weather data...")

    weather_dir = PROCESSED_DIR / "weather"
    weather_dir.mkdir(exist_ok=True)

    variables = {
        "AirTemperature": "temperature",
        "RelativeHumidity": "humidity",
        "StationPressure": "pressure",
        "Precipitation": "precipitation",
        "SunshineDuration": "sunshine",
        "VisibilityAuto": "visibility",
        "DewPointTemperature": "dew_point",
        "WindSpeed,WindDirection": "wind"
    }

    weather = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-04-01",
            periods=720,
            freq="h"
        )
    })

    hours = [str(h) for h in range(1, 25)]

    for filename_part, variable in variables.items():

        matches = list(
            WEATHER_DIR.glob(
                f"*{filename_part}-hour.csv"
            )
        )

        if len(matches) != 1:
            raise ValueError(
                f"Expected one file for {variable}, "
                f"found {len(matches)}"
            )

        path = matches[0]

        print(f"Reading: {path.name}")

        raw = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype=str
        )

        day_column = raw.columns[0]

        raw["day"] = pd.to_numeric(
            raw[day_column],
            errors="coerce"
        )

        raw = raw[
            raw["day"].between(1, 30)
        ].copy()

        long = raw.melt(
            id_vars=["day"],
            value_vars=hours,
            var_name="hour",
            value_name="value"
        )

        long["hour"] = long["hour"].astype(int)

        # Hour 1 represents the first hourly period.
        # Hour 24 represents the final hourly period.

        long["timestamp"] = (
            pd.Timestamp("2026-04-01")
            + pd.to_timedelta(
                long["day"] - 1,
                unit="D"
            )
            + pd.to_timedelta(
                long["hour"] - 1,
                unit="h"
            )
        )

        long["value"] = (
            long["value"].str.strip()
        )

        if variable == "wind":

            wind = long["value"].str.split(
                "/",
                n=1,
                expand=True
            )

            long["wind_speed"] = pd.to_numeric(
                wind[0].str.strip(),
                errors="coerce"
            )

            long["wind_direction"] = pd.to_numeric(
                wind[1].str.strip(),
                errors="coerce"
            )

            # Direction 0 indicates calm or
            # undefined direction in this dataset.

            long.loc[
                long["wind_direction"] == 0,
                "wind_direction"
            ] = np.nan

            selected = long[
                [
                    "timestamp",
                    "wind_speed",
                    "wind_direction"
                ]
            ]

        elif variable == "precipitation":

            # Preserve trace precipitation separately.

            long["trace_rain"] = (
                long["value"] == "T"
            )

            long["precipitation"] = pd.to_numeric(
                long["value"].replace("T", "0"),
                errors="coerce"
            )

            selected = long[
                [
                    "timestamp",
                    "precipitation",
                    "trace_rain"
                ]
            ]

        else:

            long[variable] = pd.to_numeric(
                long["value"],
                errors="coerce"
            )

            selected = long[
                ["timestamp", variable]
            ]

        weather = weather.merge(
            selected,
            on="timestamp",
            how="left",
            validate="one_to_one"
        )

    # ==========================================
    # Weather-derived variables
    # ==========================================

    weather["rainy"] = (
        (weather["precipitation"] > 0)
        | weather["trace_rain"]
    ).where(weather["precipitation"].notna())

    weather["hour_of_day"] = (
        weather["timestamp"].dt.hour
    )

    # Approximate daytime classification.

    weather["daytime"] = (
        weather["hour_of_day"].between(6, 17)
    )

    # Circular representation of wind direction.

    direction_rad = np.radians(
        weather["wind_direction"]
    )

    weather["wind_direction_sin"] = np.sin(
        direction_rad
    )

    weather["wind_direction_cos"] = np.cos(
        direction_rad
    )

    # ==========================================
    # Surface atmospheric refractivity
    # ==========================================

    temperature_k = (
        weather["temperature"] + 273.15
    )

    # Water vapor pressure from dew point, hPa.

    vapor_pressure = 6.112 * np.exp(
        17.67 * weather["dew_point"]
        / (weather["dew_point"] + 243.5)
    )

    weather["vapor_pressure"] = vapor_pressure

    # Radio refractivity in N-units.

    weather["refractivity"] = (
        77.6 * weather["pressure"]
        / temperature_k

        + 373000 * vapor_pressure
        / temperature_k ** 2
    )

    weather = weather.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    assert len(weather) == 720
    assert weather["timestamp"].is_unique

    weather.to_parquet(
        weather_dir / "hourly_weather.parquet",
        index=False
    )

    weather.to_csv(
        TABLES_DIR / "hourly_weather.csv",
        index=False
    )

    print("\nWeather data preview:")
    print(weather.head().to_string(index=False))

    print("\nMissing values:")
    print(weather.isna().sum())

    print("\nWeather summary:")
    print(
        weather.describe()
        .round(2)
        .to_string()
    )

    print(f"\nTotal weather hours: {len(weather)}")

    print(
        "Trace precipitation hours:",
        weather["trace_rain"].sum()
    )

    print("\nWeather preprocessing complete!")

    return weather


def aggregate_hourly_ais():

    print("\nAggregating AIS data by hour...")

    reception_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    con = duckdb.connect()

    con.execute("SET memory_limit = '4GB'")

    hourly = con.execute(f"""

        SELECT

            DATE_TRUNC(
                'hour',
                timestamp
                + INTERVAL '{AIS_TIME_OFFSET_HOURS} hours'
            ) AS timestamp,

            COUNT(*) AS analyzed_intervals,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            SUM(received_messages)
                AS received_messages,

            SUM(expected_messages)
                AS expected_messages,

            SUM(estimated_missing_messages)
                AS estimated_missing_messages,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent,

            100.0 * SUM(estimated_missing_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS loss_percent,

            AVG(interval_sec)
                AS mean_interval_sec,

            AVG(excess_interval_sec)
                AS mean_excess_interval_sec,

            MEDIAN(excess_interval_sec)
                AS median_excess_interval_sec,

            AVG(distance_nm)
                AS mean_distance_nm,

            MEDIAN(distance_nm)
                AS median_distance_nm,

            QUANTILE_CONT(distance_nm, 0.95)
                AS p95_distance_nm,

            MAX(distance_nm)
                AS max_distance_nm,

            AVG(previous_speed)
                AS mean_speed,

            100.0 * AVG(
                CASE WHEN ais_class = 'A'
                    THEN 1.0 ELSE 0.0
                END
            ) AS class_a_percent,

            SUM(
                CASE
                    WHEN distance_nm >= {LONG_DISTANCE_NM}
                    THEN received_messages
                    ELSE 0
                END
            ) AS long_distance_messages,

            100.0 * SUM(
                CASE
                    WHEN distance_nm >= {LONG_DISTANCE_NM}
                    THEN received_messages
                    ELSE 0
                END
            ) / NULLIF(
                SUM(received_messages), 0
            ) AS long_distance_percent,

            100.0 * SUM(
                CASE
                    WHEN distance_nm >= {LONG_DISTANCE_NM}
                    THEN received_messages
                    ELSE 0
                END
            ) / NULLIF(
                SUM(
                    CASE
                        WHEN distance_nm >= {LONG_DISTANCE_NM}
                        THEN expected_messages
                        ELSE 0
                    END
                ), 0
            ) AS long_distance_reception

        FROM read_parquet('{reception_path}')

        WHERE distance_nm BETWEEN 0
            AND {MAX_DISTANCE_NM}

        AND previous_speed BETWEEN 0
            AND {MAX_SPEED_KNOTS}

        AND speed BETWEEN 0
            AND {MAX_SPEED_KNOTS}

        GROUP BY 1

        ORDER BY 1

    """).df()

    con.close()

    hourly.to_csv(
        TABLES_DIR / "hourly_ais_statistics.csv",
        index=False
    )

    print(f"Total AIS hours: {len(hourly)}")

    print(hourly.head().to_string(index=False))

    return hourly


def generate_weather_analysis():

    weather = preprocess_weather()

    hourly = aggregate_hourly_ais()

    # ==========================================
    # Merge weather and AIS
    # ==========================================

    print("\nMerging AIS and weather observations...")

    merged = hourly.merge(
        weather,
        on="timestamp",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError(
            "No matching AIS and weather timestamps."
        )

    print(f"Weather hours: {len(weather)}")
    print(f"AIS hours: {len(hourly)}")
    print(f"Matched hours: {len(merged)}")

    merged.to_csv(
        TABLES_DIR / "hourly_ais_weather.csv",
        index=False
    )

    merged.to_parquet(
        PROCESSED_DIR
        / "weather"
        / "hourly_ais_weather.parquet",
        index=False
    )

    # ==========================================
    # Correlation analysis
    # ==========================================

    weather_variables = [
        "temperature",
        "humidity",
        "pressure",
        "precipitation",
        "wind_speed",
        "wind_direction_sin",
        "wind_direction_cos",
        "sunshine",
        "visibility",
        "dew_point",
        "refractivity"
    ]

    ais_variables = [
        "reception_percent",
        "mean_excess_interval_sec",
        "mean_distance_nm",
        "p95_distance_nm",
        "max_distance_nm",
        "long_distance_percent",
        "long_distance_reception",
        "unique_vessels"
    ]

    selected = merged[
        weather_variables + ais_variables
    ]

    pearson = selected.corr(
        method="pearson",
        min_periods=30
    ).loc[
        weather_variables,
        ais_variables
    ]

    spearman = selected.corr(
        method="spearman",
        min_periods=30
    ).loc[
        weather_variables,
        ais_variables
    ]

    pearson.to_csv(
        TABLES_DIR / "weather_pearson_correlation.csv"
    )

    spearman.to_csv(
        TABLES_DIR / "weather_spearman_correlation.csv"
    )

    print("\nPearson correlations:")
    print(pearson.round(3).to_string())

    print("\nSpearman correlations:")
    print(spearman.round(3).to_string())

    # ==========================================
    # Plotting helpers
    # ==========================================

    plt.style.use("seaborn-v0_8-whitegrid")

    def save_figure(filename):

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {filename}")

    def heatmap(matrix, title, filename):

        fig, ax = plt.subplots(
            figsize=(15, 9)
        )

        image = ax.imshow(
            matrix.values,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )

        ax.set_xticks(
            range(len(matrix.columns))
        )

        ax.set_xticklabels(
            [
                x.replace("_", " ")
                for x in matrix.columns
            ],
            rotation=45,
            ha="right"
        )

        ax.set_yticks(
            range(len(matrix.index))
        )

        ax.set_yticklabels(
            [
                x.replace("_", " ")
                for x in matrix.index
            ]
        )

        for i in range(len(matrix.index)):

            for j in range(len(matrix.columns)):

                value = matrix.iloc[i, j]

                if np.isfinite(value):

                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if abs(value) > 0.6
                            else "black"
                        )
                    )

        fig.colorbar(
            image,
            ax=ax,
            label="Correlation coefficient"
        )

        ax.set_title(title)
        ax.grid(False)

        save_figure(filename)

    heatmap(
        pearson,
        "Pearson Correlation: Weather and AIS",
        "28_weather_pearson.png"
    )

    heatmap(
        spearman,
        "Spearman Correlation: Weather and AIS",
        "29_weather_spearman.png"
    )

    # ==========================================
    # Weather versus reception scatter plots
    # ==========================================

    scatter_variables = [
        ("temperature", "Temperature (°C)"),
        ("humidity", "Relative humidity (%)"),
        ("pressure", "Station pressure (hPa)"),
        ("precipitation", "Precipitation (mm)"),
        ("wind_speed", "Wind speed (m/s)"),
        ("sunshine", "Sunshine duration (h)"),
        ("visibility", "Visibility (km)"),
        ("dew_point", "Dew point (°C)"),
        ("refractivity", "Refractivity (N-units)")
    ]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 12)
    )

    for ax, (variable, label) in zip(
        axes.flat,
        scatter_variables
    ):

        valid = merged[
            [variable, "reception_percent"]
        ].dropna()

        ax.scatter(
            valid[variable],
            valid["reception_percent"],
            s=10,
            alpha=0.35,
            color="steelblue"
        )

        if (
            len(valid) >= 2
            and valid[variable].nunique() > 1
        ):

            slope, intercept = np.polyfit(
                valid[variable],
                valid["reception_percent"],
                1
            )

            x = np.linspace(
                valid[variable].min(),
                valid[variable].max(),
                100
            )

            ax.plot(
                x,
                slope * x + intercept,
                color="red"
            )

        r = pearson.loc[
            variable,
            "reception_percent"
        ]

        ax.set_title(f"Pearson r = {r:.3f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Estimated reception (%)")

    fig.suptitle(
        "Meteorological Conditions and AIS Reception",
        fontsize=16
    )

    save_figure(
        "30_weather_reception_scatter.png"
    )

    # ==========================================
    # Rainy versus dry conditions
    # ==========================================

    rainy = merged[
        merged["rainy"] == True
    ]

    dry = merged[
        merged["rainy"] == False
    ]

    plt.figure(figsize=(8, 6))

    plt.boxplot(
        [
            dry["reception_percent"].dropna(),
            rainy["reception_percent"].dropna()
        ],
        tick_labels=[
            f"Dry (n={len(dry)})",
            f"Rainy (n={len(rainy)})"
        ],
        patch_artist=True
    )

    plt.ylabel("Estimated reception (%)")

    plt.title(
        "AIS Reception During Rainy and Dry Hours"
    )

    save_figure(
        "31_rainy_vs_dry.png"
    )

    # ==========================================
    # Daytime versus nighttime
    # ==========================================

    day = merged[merged["daytime"]]
    night = merged[~merged["daytime"]]

    plt.figure(figsize=(8, 6))

    plt.boxplot(
        [
            day["reception_percent"].dropna(),
            night["reception_percent"].dropna()
        ],
        tick_labels=[
            f"Day (n={len(day)})",
            f"Night (n={len(night)})"
        ],
        patch_artist=True
    )

    plt.ylabel("Estimated reception (%)")

    plt.title(
        "Daytime and Nighttime AIS Reception"
    )

    save_figure(
        "32_day_vs_night.png"
    )

    # ==========================================
    # Refractivity and reception range
    # ==========================================

    plt.figure(figsize=(10, 6))

    plt.scatter(
        merged["refractivity"],
        merged["p95_distance_nm"],
        alpha=0.4,
        s=15,
        color="steelblue"
    )

    plt.xlabel("Surface refractivity (N-units)")

    plt.ylabel(
        "95th percentile reception distance (NM)"
    )

    plt.title(
        "Atmospheric Refractivity and AIS Reception Range"
    )

    save_figure(
        "33_refractivity_vs_distance.png"
    )

    # ==========================================
    # Hourly time series
    # ==========================================

    fig, axes = plt.subplots(
        3, 1,
        figsize=(16, 10),
        sharex=True
    )

    axes[0].plot(
        merged["timestamp"],
        merged["reception_percent"]
    )

    axes[0].set_ylabel("Reception (%)")

    axes[1].plot(
        merged["timestamp"],
        merged["refractivity"],
        color="darkorange"
    )

    axes[1].set_ylabel("Refractivity")

    axes[2].plot(
        merged["timestamp"],
        merged["p95_distance_nm"],
        color="seagreen"
    )

    axes[2].set_ylabel("P95 distance (NM)")
    axes[2].set_xlabel("Date")

    fig.suptitle(
        "Hourly AIS and Atmospheric Conditions: April 2026"
    )

    save_figure(
        "34_weather_ais_time_series.png"
    )

    # ==========================================
    # Group summaries
    # ==========================================

    summaries = []

    for name, group in [
        ("Dry", dry),
        ("Rainy", rainy),
        ("Daytime", day),
        ("Nighttime", night)
    ]:

        expected = group["expected_messages"].sum()

        summaries.append({
            "condition": name,
            "hours": len(group),

            "weighted_reception_percent": (
                100 * group["received_messages"].sum()
                / expected
                if expected > 0
                else np.nan
            ),

            "mean_hourly_reception": (
                group["reception_percent"].mean()
            ),

            "mean_p95_distance": (
                group["p95_distance_nm"].mean()
            ),

            "mean_refractivity": (
                group["refractivity"].mean()
            )
        })

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        TABLES_DIR / "weather_condition_summary.csv",
        index=False
    )

    print("\nWeather condition summary:")

    print(
        summary.round(3).to_string(index=False)
    )

    print("\nWeather analysis complete!")
