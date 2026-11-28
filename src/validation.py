
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    FIGURES_DIR
)


def generate_validation_analysis():

    print("\nGenerating sensitivity analysis...")

    data = pd.read_parquet(
        PROCESSED_DIR
        / "weather"
        / "regression_dataset.parquet"
    )

    weather = pd.read_parquet(
        PROCESSED_DIR
        / "weather"
        / "hourly_weather.parquet"
    )

    baseline = (
        "reception_percent ~ "
        "C(distance_band) + "
        "C(speed_band) + "
        "C(ais_class) + "
        "C(direction_sector) + "
        "log_traffic + "
        "C(hour)"
    )

    results = []

    def fit_model(
        name,
        subset,
        variable="rain_indicator"
    ):

        subset = subset.dropna(
            subset=[variable]
        ).copy()

        if (
            len(subset) < 100
            or subset["date"].nunique() < 10
            or subset[variable].nunique() < 2
        ):
            print(f"Skipping {name}")
            return

        model = smf.wls(
            formula=baseline + f" + {variable}",
            data=subset,
            weights=subset["expected"]
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": subset["date"]
            },
            use_t=True
        )

        ci = model.conf_int().loc[variable]

        result = {
            "scenario": name,
            "groups": len(subset),
            "hours": subset["timestamp"].nunique(),
            "days": subset["date"].nunique(),
            "intervals": subset["observations"].sum(),
            "coefficient": model.params[variable],
            "ci_lower": ci.iloc[0],
            "ci_upper": ci.iloc[1],
            "p_value": model.pvalues[variable],
            "r_squared": model.rsquared
        }

        results.append(result)

        print(
            f"{name}: "
            f"{result['coefficient']:.3f} pp, "
            f"p={result['p_value']:.4f}"
        )

        return model

    # ==========================================
    # 1. Reference model
    # ==========================================

    print("\nTesting reference model...")

    reference = fit_model(
        "Reference",
        data
    )

    # ==========================================
    # 2. Distance sensitivity
    # ==========================================

    print("\nTesting distance thresholds...")

    for limit in [25, 50, 100, 150]:

        subset = data[
            data["distance_band"] < limit
        ]

        fit_model(
            f"Distance below {limit} NM",
            subset
        )

    # ==========================================
    # 3. Minimum group size sensitivity
    # ==========================================

    print("\nTesting minimum group sizes...")

    for minimum in [50, 100, 200]:

        subset = data[
            data["observations"] >= minimum
        ]

        fit_model(
            f"Minimum {minimum} intervals",
            subset
        )

    # ==========================================
    # 4. AIS class sensitivity
    # ==========================================

    print("\nTesting AIS classes...")

    for ais_class in ["A", "B"]:

        subset = data[
            data["ais_class"] == ais_class
        ]

        fit_model(
            f"Class {ais_class} only",
            subset
        )

    # ==========================================
    # 5. Speed sensitivity
    # ==========================================

    print("\nTesting speed thresholds...")

    for limit in [15, 25, 30]:

        subset = data[
            data["speed_band"] < limit
        ]

        fit_model(
            f"Previous speed below {limit} knots",
            subset
        )

    # ==========================================
    # 6. Weather timestamp sensitivity
    # ==========================================

    print("\nTesting weather time alignment...")

    for offset in [-8, -1, 1, 8]:

        shifted = weather[
            ["timestamp", "rainy"]
        ].copy()

        shifted["timestamp"] += pd.to_timedelta(
            offset,
            unit="h"
        )

        shifted = shifted.rename(
            columns={"rainy": "shifted_rain"}
        )

        subset = data.merge(
            shifted,
            on="timestamp",
            how="inner",
            validate="many_to_one"
        )

        subset["shifted_rain"] = (
            subset["shifted_rain"].astype(float)
        )

        fit_model(
            f"Weather shifted {offset:+d} hours",
            subset,
            variable="shifted_rain"
        )

    # ==========================================
    # Save sensitivity results
    # ==========================================

    summary = pd.DataFrame(results)

    summary.to_csv(
        TABLES_DIR / "sensitivity_analysis.csv",
        index=False
    )

    print("\nSensitivity analysis results:")

    print(
        summary.round(4).to_string(index=False)
    )

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    for i, row in summary.iterrows():

        color = (
            "seagreen"
            if row["ci_lower"] > 0
            else "indianred"
            if row["ci_upper"] < 0
            else "gray"
        )

        ax.errorbar(
            row["coefficient"],
            i,
            xerr=[
                [
                    row["coefficient"]
                    - row["ci_lower"]
                ],
                [
                    row["ci_upper"]
                    - row["coefficient"]
                ]
            ],
            fmt="o",
            color=color,
            capsize=4
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--"
    )

    if reference is not None:

        ax.axvline(
            reference.params["rain_indicator"],
            color="steelblue",
            linestyle=":",
            label="Reference estimate"
        )

        ax.legend()

    ax.set_yticks(range(len(summary)))

    ax.set_yticklabels(
        summary["scenario"]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Adjusted rainy vs. dry reception "
        "(percentage points)"
    )

    ax.set_title(
        "Sensitivity Analysis of Rain Association\n"
        "95% confidence intervals clustered by day"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "39_sensitivity_analysis.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # 7. Leave-one-day-out sensitivity
    # ==========================================

    print("\nRunning leave-one-day-out analysis...")

    daily_results = []

    for date in sorted(data["date"].unique()):

        subset = data[
            data["date"] != date
        ]

        model = smf.wls(
            formula=baseline + " + rain_indicator",
            data=subset,
            weights=subset["expected"]
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": subset["date"]
            },
            use_t=True
        )

        ci = model.conf_int().loc[
            "rain_indicator"
        ]

        daily_results.append({
            "excluded_date": date,
            "coefficient": model.params[
                "rain_indicator"
            ],
            "ci_lower": ci.iloc[0],
            "ci_upper": ci.iloc[1],
            "p_value": model.pvalues[
                "rain_indicator"
            ]
        })

        print(
            f"Excluded {date}: "
            f"{model.params['rain_indicator']:.3f} pp"
        )

    daily = pd.DataFrame(daily_results)

    daily.to_csv(
        TABLES_DIR
        / "leave_one_day_out.csv",
        index=False
    )

    daily["excluded_date"] = pd.to_datetime(
        daily["excluded_date"]
    )

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    ax.plot(
        daily["excluded_date"],
        daily["coefficient"],
        marker="o",
        color="steelblue",
        label="Estimated rain association"
    )

    ax.fill_between(
        daily["excluded_date"],
        daily["ci_lower"],
        daily["ci_upper"],
        alpha=0.2,
        color="steelblue",
        label="95% confidence interval"
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    if reference is not None:

        ax.axhline(
            reference.params["rain_indicator"],
            color="darkorange",
            linestyle=":",
            label="Full dataset estimate"
        )

    ax.set_xlabel("Excluded date")

    ax.set_ylabel(
        "Adjusted rain association (pp)"
    )

    ax.set_title(
        "Leave-One-Day-Out Sensitivity Analysis"
    )

    ax.legend()

    fig.autofmt_xdate()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "40_leave_one_day_out.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # Final summary
    # ==========================================

    print("\nLeave-one-day-out summary:")

    print(
        daily["coefficient"]
        .describe()
        .round(4)
    )

    print(
        "Positive coefficients:",
        (daily["coefficient"] > 0).sum(),
        "/",
        len(daily)
    )

    print(
        "Significant positive coefficients:",
        (daily["ci_lower"] > 0).sum(),
        "/",
        len(daily)
    )

    print("\nSaved: 39_sensitivity_analysis.png")
    print("Saved: 40_leave_one_day_out.png")

    print("\nValidation analysis complete!")
