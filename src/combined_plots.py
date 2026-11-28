
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    TABLES_DIR,
    FIGURES_DIR,
    MAX_DISTANCE_NM
)


def generate_combined_plots():

    print("\nGenerating combined plots...")

    # Load existing aggregated statistics
    distance = pd.read_csv(
        TABLES_DIR / "statistics_by_distance.csv"
    )

    plt.style.use("seaborn-v0_8-whitegrid")

    # ==========================================
    # 1. Excess interval and observation count
    # ==========================================

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13, 9),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 1]
        }
    )

    # Top: excess reporting interval

    ax1.scatter(
        distance["distance_bin_nm"],
        distance["mean_excess"],
        color="indianred",
        s=25,
        label="Mean"
    )

    ax1.scatter(
        distance["distance_bin_nm"],
        distance["median_excess"],
        color="steelblue",
        s=25,
        label="Median"
    )

    ax1.set_ylabel(
        "Excess reporting interval (seconds)"
    )

    ax1.set_title(
        "Excess AIS Reporting Interval by Distance"
    )

    ax1.legend()

    # Bottom: number of observations

    ax2.bar(
        distance["distance_bin_nm"],
        distance["observations"],
        width=0.8,
        color="slategray"
    )

    ax2.set_yscale("log")

    ax2.set_ylabel(
        "Observations (log scale)"
    )

    ax2.set_xlabel(
        "Distance from receiver (nautical miles)"
    )

    ax2.set_xlim(
        -0.5,
        MAX_DISTANCE_NM + 0.5
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "14_excess_interval_with_observations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: 14_excess_interval_with_observations.png")

    # ==========================================
    # 2. Reception ratio and observation count
    # ==========================================

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13, 9),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 1]
        }
    )

    # Top: reception ratio

    ax1.scatter(
        distance["distance_bin_nm"],
        distance["reception_percent"],
        color="steelblue",
        s=25
    )

    ax1.set_ylabel(
        "Estimated reception (%)"
    )

    ax1.set_title(
        "AIS Reception Ratio by Distance"
    )

    ax1.set_ylim(0, 105)

    # Bottom: number of observations

    ax2.bar(
        distance["distance_bin_nm"],
        distance["observations"],
        width=0.8,
        color="slategray"
    )

    ax2.set_yscale("log")

    ax2.set_ylabel(
        "Observations (log scale)"
    )

    ax2.set_xlabel(
        "Distance from receiver (nautical miles)"
    )

    ax2.set_xlim(
        -0.5,
        MAX_DISTANCE_NM + 0.5
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "15_reception_with_observations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: 15_reception_with_observations.png")

    print("\nCombined plots complete!")
