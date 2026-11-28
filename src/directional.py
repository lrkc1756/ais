
import duckdb
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    NUM_SECTORS,
    MAX_DISTANCE_NM,
    MIN_BIN_OBSERVATIONS
)


def generate_directional_analysis():

    print("\nGenerating directional analysis...")

    input_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    plt.style.use("seaborn-v0_8-whitegrid")

    sector_width = 360 / NUM_SECTORS

    # Distance resolution for polar heatmaps
    distance_step = 5

    # ==========================================
    # Helper functions
    # ==========================================

    def save_figure(fig, filename):

        fig.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {filename}")

    def configure_polar_axis(ax):

        # North at the top
        ax.set_theta_zero_location("N")

        # Clockwise bearing angles
        ax.set_theta_direction(-1)

        ax.set_xticks(
            np.deg2rad(
                [0, 45, 90, 135, 180, 225, 270, 315]
            )
        )

        ax.set_xticklabels(
            ["N", "NE", "E", "SE",
             "S", "SW", "W", "NW"]
        )

    # ==========================================
    # 1. Aggregate statistics by sector
    # ==========================================

    sectors = con.execute(f"""
        SELECT

            CAST(direction_sector AS INTEGER)
                AS direction_sector,

            COUNT(*) AS observations,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            SUM(received_messages)
                AS received,

            SUM(expected_messages)
                AS expected,

            SUM(estimated_missing_messages)
                AS missing,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent,

            100.0 * SUM(estimated_missing_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS loss_percent,

            AVG(distance_nm)
                AS mean_distance,

            MEDIAN(distance_nm)
                AS median_distance,

            AVG(interval_sec)
                AS mean_interval,

            AVG(excess_interval_sec)
                AS mean_excess,

            MEDIAN(excess_interval_sec)
                AS median_excess

        FROM read_parquet('{input_path}')

        WHERE direction_sector >= 0
            AND direction_sector < {NUM_SECTORS}
            AND bearing >= 0
            AND bearing <= 360

        GROUP BY 1

        HAVING COUNT(*) >= {MIN_BIN_OBSERVATIONS}

        ORDER BY 1

    """).df()

    sectors["sector_number"] = (
        sectors["direction_sector"] + 1
    )

    sectors["bearing_start"] = (
        sectors["direction_sector"] * sector_width
    )

    sectors["bearing_end"] = (
        sectors["bearing_start"] + sector_width
    )

    sectors["bearing_center"] = (
        sectors["bearing_start"] + sector_width / 2
    )

    sectors.to_csv(
        TABLES_DIR / "statistics_by_direction.csv",
        index=False
    )

    angles = np.deg2rad(
        sectors["bearing_center"].to_numpy()
    )

    bar_width = np.deg2rad(sector_width) * 0.95

    # ==========================================
    # 2. Directional reception ratio
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 10),
        subplot_kw={"projection": "polar"}
    )

    configure_polar_axis(ax)

    reception = sectors[
        "reception_percent"
    ].to_numpy()

    cmap = plt.get_cmap("RdYlGn")
    norm = Normalize(vmin=0, vmax=100)

    ax.bar(
        angles,
        reception,
        width=bar_width,
        color=cmap(norm(reception)),
        edgecolor="white",
        linewidth=0.5
    )

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])

    ax.set_yticklabels(
        ["20%", "40%", "60%", "80%", "100%"]
    )

    ax.set_title(
        "Estimated AIS Reception by Direction",
        pad=25,
        fontsize=15
    )

    sm = ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    sm.set_array([])

    fig.colorbar(
        sm,
        ax=ax,
        pad=0.10,
        shrink=0.75,
        label="Estimated reception (%)"
    )

    save_figure(
        fig,
        "16_directional_reception.png"
    )

    # ==========================================
    # 3. Directional excess reporting interval
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 10),
        subplot_kw={"projection": "polar"}
    )

    configure_polar_axis(ax)

    ax.bar(
        angles,
        sectors["mean_excess"],
        width=bar_width,
        color="indianred",
        alpha=0.75,
        label="Mean excess interval"
    )

    ax.scatter(
        angles,
        sectors["median_excess"],
        color="navy",
        s=25,
        label="Median excess interval",
        zorder=3
    )

    ax.set_title(
        "Excess AIS Reporting Interval by Direction (s)",
        pad=25,
        fontsize=15
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15)
    )

    save_figure(
        fig,
        "17_directional_excess_interval.png"
    )

    # ==========================================
    # 4. Directional observation count
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(10, 10),
        subplot_kw={"projection": "polar"}
    )

    configure_polar_axis(ax)

    log_counts = np.log10(
        sectors["observations"].to_numpy()
    )

    ax.bar(
        angles,
        log_counts,
        width=bar_width,
        color="steelblue",
        edgecolor="white",
        linewidth=0.5
    )

    max_tick = int(
        np.ceil(log_counts.max())
    ) if len(log_counts) else 1

    ticks = np.arange(1, max_tick + 1)

    ax.set_yticks(ticks)

    ax.set_yticklabels(
        [f"{10 ** int(t):,}" for t in ticks]
    )

    ax.set_ylim(0, max_tick)

    ax.set_title(
        "AIS Observations by Direction\n"
        "(logarithmic radial scale)",
        pad=25,
        fontsize=15
    )

    save_figure(
        fig,
        "18_directional_observations.png"
    )

    # ==========================================
    # 5. Aggregate by direction AND distance
    # ==========================================

    directional_distance = con.execute(f"""
        SELECT

            CAST(direction_sector AS INTEGER)
                AS direction_sector,

            CAST(
                FLOOR(distance_nm / {distance_step})
                AS INTEGER
            ) AS radial_bin,

            COUNT(*) AS observations,

            COUNT(DISTINCT mmsi)
                AS unique_vessels,

            SUM(received_messages)
                AS received,

            SUM(expected_messages)
                AS expected,

            SUM(estimated_missing_messages)
                AS missing,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS reception_percent,

            AVG(excess_interval_sec)
                AS mean_excess,

            MEDIAN(excess_interval_sec)
                AS median_excess

        FROM read_parquet('{input_path}')

        WHERE direction_sector >= 0
            AND direction_sector < {NUM_SECTORS}

            AND bearing >= 0
            AND bearing <= 360

            AND distance_nm >= 0
            AND distance_nm < {MAX_DISTANCE_NM}

        GROUP BY 1, 2

        HAVING COUNT(*) >= {MIN_BIN_OBSERVATIONS}

        ORDER BY 2, 1

    """).df()

    directional_distance["distance_start_nm"] = (
        directional_distance["radial_bin"]
        * distance_step
    )

    directional_distance["distance_end_nm"] = (
        directional_distance["distance_start_nm"]
        + distance_step
    )

    directional_distance.to_csv(
        TABLES_DIR
        / "statistics_by_direction_and_distance.csv",
        index=False
    )

    # ==========================================
    # 6. Create polar heatmap matrices
    # ==========================================

    num_radial_bins = int(
        np.ceil(MAX_DISTANCE_NM / distance_step)
    )

    reception_matrix = np.full(
        (num_radial_bins, NUM_SECTORS),
        np.nan
    )

    excess_matrix = np.full(
        (num_radial_bins, NUM_SECTORS),
        np.nan
    )

    for row in directional_distance.itertuples():

        r = int(row.radial_bin)
        s = int(row.direction_sector)

        if (
            0 <= r < num_radial_bins
            and 0 <= s < NUM_SECTORS
        ):

            reception_matrix[r, s] = (
                row.reception_percent
            )

            excess_matrix[r, s] = (
                row.mean_excess
            )

    theta_edges = np.linspace(
        0,
        2 * np.pi,
        NUM_SECTORS + 1
    )

    radial_edges = np.minimum(
        np.arange(num_radial_bins + 1)
        * distance_step,
        MAX_DISTANCE_NM
    )

    # ==========================================
    # 7. Reception heatmap
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(11, 10),
        subplot_kw={"projection": "polar"}
    )

    configure_polar_axis(ax)

    ax.grid(False)
    ax.set_facecolor("#e5e5e5")

    mesh = ax.pcolormesh(
        theta_edges,
        radial_edges,
        np.ma.masked_invalid(reception_matrix),
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        shading="flat"
    )

    ax.set_ylim(0, MAX_DISTANCE_NM)

    ax.set_title(
        "AIS Reception by Direction and Distance\n"
        "Gray = insufficient observations",
        pad=25,
        fontsize=15
    )

    ax.grid(True, alpha=0.3)

    fig.colorbar(
        mesh,
        ax=ax,
        pad=0.10,
        shrink=0.75,
        label="Estimated reception (%)"
    )

    save_figure(
        fig,
        "19_direction_distance_reception.png"
    )

    # ==========================================
    # 8. Excess interval heatmap
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(11, 10),
        subplot_kw={"projection": "polar"}
    )

    configure_polar_axis(ax)

    ax.grid(False)
    ax.set_facecolor("#e5e5e5")

    mesh = ax.pcolormesh(
        theta_edges,
        radial_edges,
        np.ma.masked_invalid(excess_matrix),
        cmap="YlOrRd",
        vmin=0,
        shading="flat"
    )

    ax.set_ylim(0, MAX_DISTANCE_NM)

    ax.set_title(
        "Mean Excess Reporting Interval\n"
        "by Direction and Distance",
        pad=25,
        fontsize=15
    )

    ax.grid(True, alpha=0.3)

    fig.colorbar(
        mesh,
        ax=ax,
        pad=0.10,
        shrink=0.75,
        label="Mean excess interval (seconds)"
    )

    save_figure(
        fig,
        "20_direction_distance_excess.png"
    )

    # ==========================================
    # 9. Print results
    # ==========================================

    print("\nDirectional statistics:")

    print(
        sectors[
            [
                "sector_number",
                "bearing_start",
                "bearing_end",
                "observations",
                "unique_vessels",
                "reception_percent",
                "mean_distance",
                "mean_excess"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nFive sectors with lowest reception:")

    print(
        sectors.nsmallest(
            5,
            "reception_percent"
        )[
            [
                "sector_number",
                "bearing_start",
                "bearing_end",
                "reception_percent",
                "observations",
                "unique_vessels",
                "mean_distance"
            ]
        ].round(2).to_string(index=False)
    )

    con.close()

    print("\nDirectional analysis complete!")
