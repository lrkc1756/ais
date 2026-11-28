
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    FIGURES_DIR
)

from src.weather import AIS_TIME_OFFSET_HOURS


MAX_DISTANCE_NM = 200
MAX_SPEED_KNOTS = 40

DISTANCE_BAND_NM = 5
SPEED_BAND_KNOTS = 5

MIN_OBSERVATIONS = 30


def generate_regression_analysis():

    print("\nGenerating regression analysis...")

    reception_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    weather_path = (
        PROCESSED_DIR
        / "weather"
        / "hourly_weather.parquet"
    )

    con = duckdb.connect()

    con.execute("SET memory_limit = '4GB'")

    # ==========================================
    # Aggregate AIS observations
    # ==========================================

    print("\nAggregating AIS regression groups...")

    data = con.execute(f"""

        WITH clean AS (

            SELECT

                DATE_TRUNC(
                    'hour',
                    timestamp
                    + INTERVAL '{AIS_TIME_OFFSET_HOURS} hours'
                ) AS timestamp,

                mmsi,
                ais_class,
                direction_sector,
                distance_nm,
                previous_speed,
                received_messages,
                expected_messages,
                excess_interval_sec,

                FLOOR(
                    distance_nm / {DISTANCE_BAND_NM}
                ) * {DISTANCE_BAND_NM}
                    AS distance_band,

                FLOOR(
                    previous_speed / {SPEED_BAND_KNOTS}
                ) * {SPEED_BAND_KNOTS}
                    AS speed_band

            FROM read_parquet('{reception_path}')

            WHERE distance_nm BETWEEN 0
                AND {MAX_DISTANCE_NM}

            AND previous_speed BETWEEN 0
                AND {MAX_SPEED_KNOTS}

            AND speed BETWEEN 0
                AND {MAX_SPEED_KNOTS}

            AND direction_sector IS NOT NULL

        ),

        hourly_traffic AS (

            SELECT
                timestamp,

                COUNT(DISTINCT mmsi)
                    AS hourly_unique_vessels,

                COUNT(*) AS hourly_observations

            FROM clean

            GROUP BY timestamp

        ),

        grouped AS (

            SELECT

                timestamp,
                distance_band,
                speed_band,
                ais_class,
                direction_sector,

                COUNT(*) AS observations,

                COUNT(DISTINCT mmsi)
                    AS unique_vessels,

                AVG(distance_nm)
                    AS mean_distance,

                AVG(previous_speed)
                    AS mean_speed,

                SUM(received_messages)
                    AS received,

                SUM(expected_messages)
                    AS expected,

                100.0 * SUM(received_messages)
                    / NULLIF(SUM(expected_messages), 0)
                    AS reception_percent,

                AVG(excess_interval_sec)
                    AS mean_excess

            FROM clean

            GROUP BY
                timestamp,
                distance_band,
                speed_band,
                ais_class,
                direction_sector

            HAVING COUNT(*) >= {MIN_OBSERVATIONS}

        )

        SELECT
            grouped.*,
            hourly_traffic.hourly_unique_vessels,
            hourly_traffic.hourly_observations

        FROM grouped

        JOIN hourly_traffic
            USING (timestamp)

        ORDER BY timestamp

    """).df()

    con.close()

    print(f"Regression groups: {len(data):,}")

    # ==========================================
    # Merge with weather
    # ==========================================

    weather = pd.read_parquet(weather_path)

    data = data.merge(
        weather,
        on="timestamp",
        how="inner",
        validate="many_to_one"
    )

    data["date"] = (
        data["timestamp"]
        .dt.strftime("%Y-%m-%d")
    )

    data["hour"] = data["timestamp"].dt.hour

    data["rain_indicator"] = (
        data["rainy"].astype(float)
    )

    data["log_traffic"] = np.log1p(
        data["hourly_unique_vessels"]
    )

    # Standardize continuous weather variables.
    # Coefficients then represent changes associated
    # with a one-standard-deviation increase.

    weather_variables = [
        "temperature",
        "humidity",
        "pressure",
        "precipitation",
        "wind_speed",
        "sunshine",
        "refractivity"
    ]

    # Use the same observations for all models.

    required = weather_variables + [
        "reception_percent",
        "distance_band",
        "speed_band",
        "ais_class",
        "direction_sector",
        "log_traffic",
        "rain_indicator",
        "expected",
        "date",
        "hour"
    ]

    data = data.dropna(
        subset=required
    ).copy()

    if data.empty:
        raise ValueError(
            "No valid regression observations."
        )

    # Standardize using hourly weather records,
    # rather than repeated AIS group observations.

    for variable in weather_variables:

        mean = weather[variable].mean()
        std = weather[variable].std()

        if std > 0:

            data[f"{variable}_z"] = (
                data[variable] - mean
            ) / std

        else:

            raise ValueError(
                f"No variation in {variable}"
            )

    data.to_parquet(
        PROCESSED_DIR
        / "weather"
        / "regression_dataset.parquet",
        index=False
    )

    print("\nRegression dataset summary:")

    print(f"Groups: {len(data):,}")

    print(
        "Unique hours:",
        data["timestamp"].nunique()
    )

    print(
        "Unique days:",
        data["date"].nunique()
    )

    print(
        "Analyzed AIS intervals:",
        f"{data['observations'].sum():,}"
    )

    print(
        "Expected messages:",
        f"{data['expected'].sum():,.0f}"
    )

    # ==========================================
    # Regression model specifications
    # ==========================================

    baseline = (
        "reception_percent ~ "
        "C(distance_band) + "
        "C(speed_band) + "
        "C(ais_class) + "
        "C(direction_sector) + "
        "log_traffic + "
        "C(hour)"
    )

    formulas = {

        "Model_1_Baseline":
            baseline,

        "Model_2_Weather":
            baseline
            + " + temperature_z"
            + " + humidity_z"
            + " + pressure_z"
            + " + precipitation_z"
            + " + wind_speed_z"
            + " + sunshine_z",

        "Model_3_Refractivity":
            baseline
            + " + refractivity_z",

        "Model_4_Rain":
            baseline
            + " + rain_indicator"

    }

    models = {}

    coefficient_tables = []

    model_summaries = []

    # ==========================================
    # Weighted least squares regression
    # ==========================================

    for name, formula in formulas.items():

        print(f"\nFitting {name}...")

        model = smf.wls(

            formula=formula,

            data=data,

            weights=data["expected"]

        ).fit(

            cov_type="cluster",

            cov_kwds={
                "groups": data["date"]
            },

            use_t=True

        )

        models[name] = model

        confidence = model.conf_int()

        coefficients = pd.DataFrame({

            "model": name,

            "variable": model.params.index,

            "coefficient": model.params.values,

            "standard_error": model.bse.values,

            "p_value": model.pvalues.values,

            "ci_lower": confidence.iloc[:, 0].values,

            "ci_upper": confidence.iloc[:, 1].values

        })

        coefficient_tables.append(coefficients)

        model_summaries.append({

            "model": name,

            "observations": int(model.nobs),

            "r_squared": model.rsquared,

            "adjusted_r_squared":
                model.rsquared_adj,

            "aic": model.aic,

            "bic": model.bic

        })

        with open(

            TABLES_DIR / f"{name}.txt",

            "w",

            encoding="utf-8"

        ) as file:

            file.write(
                model.summary().as_text()
            )

        print(
            f"R-squared: {model.rsquared:.4f}"
        )

        print(
            f"Adjusted R-squared: "
            f"{model.rsquared_adj:.4f}"
        )

    coefficients = pd.concat(
        coefficient_tables,
        ignore_index=True
    )

    comparison = pd.DataFrame(
        model_summaries
    )

    coefficients.to_csv(
        TABLES_DIR
        / "regression_coefficients.csv",
        index=False
    )

    comparison.to_csv(
        TABLES_DIR
        / "regression_model_comparison.csv",
        index=False
    )

    # ==========================================
    # Extract weather coefficients
    # ==========================================

    weather_effects = coefficients[

        coefficients["variable"].str.endswith("_z")

        | (
            coefficients["variable"]
            == "rain_indicator"
        )

    ].copy()

    weather_effects.to_csv(
        TABLES_DIR
        / "regression_weather_effects.csv",
        index=False
    )

    print("\nModel comparison:")

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    print("\nAdjusted weather effects:")

    print(
        weather_effects.round(4)
        .to_string(index=False)
    )

    # ==========================================
    # Plotting
    # ==========================================

    plt.style.use(
        "seaborn-v0_8-whitegrid"
    )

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
    # 35: Adjusted weather coefficients
    # ==========================================

    effects = weather_effects.reset_index(
        drop=True
    )

    labels = {

        "temperature_z": "Temperature",
        "humidity_z": "Humidity",
        "pressure_z": "Pressure",
        "precipitation_z": "Precipitation",
        "wind_speed_z": "Wind speed",
        "sunshine_z": "Sunshine",
        "refractivity_z": "Refractivity",
        "rain_indicator": "Rainy vs. dry"

    }

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for i, row in effects.iterrows():

        color = (

            "seagreen"

            if row["coefficient"] > 0

            else "indianred"

        )

        ax.errorbar(

            row["coefficient"],

            i,

            xerr=[[

                row["coefficient"]
                - row["ci_lower"]

            ], [

                row["ci_upper"]
                - row["coefficient"]

            ]],

            fmt="o",

            color=color,

            capsize=4

        )

    ax.axvline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_yticks(
        range(len(effects))
    )

    ax.set_yticklabels([

        labels.get(v, v)

        for v in effects["variable"]

    ])

    ax.invert_yaxis()

    ax.set_xlabel(
        "Adjusted reception change "
        "(percentage points)"
    )

    ax.set_title(
        "Adjusted Atmospheric Associations\n"
        "95% confidence intervals, clustered by day"
    )

    save_figure(
        "35_adjusted_weather_effects.png"
    )

    # ==========================================
    # 36: Model comparison
    # ==========================================

    plt.figure(figsize=(10, 6))

    model_labels = [

        "Baseline",
        "Weather",
        "Refractivity",
        "Rain"

    ]

    bars = plt.bar(

        model_labels,

        comparison["adjusted_r_squared"],

        color="steelblue"

    )

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    plt.ylabel("Adjusted R-squared")

    plt.title(
        "AIS Reception Regression Model Comparison"
    )

    upper = max(
        comparison["adjusted_r_squared"].max()
        * 1.15,
        0.05
    )

    lower = min(
        0,
        comparison["adjusted_r_squared"].min()
        * 1.15
    )

    plt.ylim(lower, upper)

    save_figure(
        "36_regression_model_comparison.png"
    )

    # ==========================================
    # 37: Rain effect before and after adjustment
    # ==========================================

    rainy = data[
        data["rain_indicator"] == 1
    ]

    dry = data[
        data["rain_indicator"] == 0
    ]

    rainy_reception = (
        100 * rainy["received"].sum()
        / rainy["expected"].sum()
    )

    dry_reception = (
        100 * dry["received"].sum()
        / dry["expected"].sum()
    )

    unadjusted_effect = (
        rainy_reception - dry_reception
    )

    rain_model = models["Model_4_Rain"]

    adjusted_effect = (
        rain_model.params["rain_indicator"]
    )

    rain_ci = rain_model.conf_int().loc[
        "rain_indicator"
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(

        ["Unadjusted", "Adjusted"],

        [unadjusted_effect, adjusted_effect],

        color=["steelblue", "darkorange"]

    )

    ax.errorbar(

        1,

        adjusted_effect,

        yerr=[[

            adjusted_effect - rain_ci.iloc[0]

        ], [

            rain_ci.iloc[1] - adjusted_effect

        ]],

        fmt="none",

        color="black",

        capsize=5

    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_ylabel(
        "Rainy minus dry reception "
        "(percentage points)"
    )

    ax.set_title(
        "Rain Association Before and After Adjustment"
    )

    save_figure(
        "37_adjusted_rain_effect.png"
    )

    # ==========================================
    # 38: Observed versus fitted reception
    # ==========================================

    model = models["Model_2_Weather"]

    fitted = model.fittedvalues

    observed = data["reception_percent"]

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    image = ax.hexbin(

        observed,

        fitted,

        gridsize=50,

        mincnt=1,

        bins="log",

        cmap="viridis"

    )

    fig.colorbar(
        image,
        ax=ax,
        label="Regression group count"
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="red"
    )

    ax.set_xlabel(
        "Observed estimated reception (%)"
    )

    ax.set_ylabel(
        "Fitted reception (%)"
    )

    ax.set_title(
        "Observed versus Fitted AIS Reception"
    )

    save_figure(
        "38_observed_vs_fitted.png"
    )

    # ==========================================
    # Final rain summary
    # ==========================================

    rain_summary = pd.DataFrame([{

        "dry_reception": dry_reception,

        "rainy_reception": rainy_reception,

        "unadjusted_effect_pp":
            unadjusted_effect,

        "adjusted_effect_pp":
            adjusted_effect,

        "ci_lower": rain_ci.iloc[0],

        "ci_upper": rain_ci.iloc[1],

        "p_value":
            rain_model.pvalues["rain_indicator"]

    }])

    rain_summary.to_csv(

        TABLES_DIR
        / "regression_rain_summary.csv",

        index=False

    )

    print("\nRain effect summary:")

    print(
        rain_summary.round(4)
        .to_string(index=False)
    )

    print(
        "\nRegression analysis complete!"
    )
