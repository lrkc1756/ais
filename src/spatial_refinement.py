
import duckdb
import numpy as np
import folium
import branca.colormap as cm
import matplotlib.pyplot as plt

from config import (
    PROCESSED_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    MAPS_DIR,
    RECEIVER_LAT,
    RECEIVER_LON,
    GRID_SIZE_DEG,
    MIN_GRID_OBSERVATIONS,
    ANOMALY_PERCENTILE
)


def generate_spatial_refinement():

    print("\nGenerating refined spatial analysis...")

    reception_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    missing_path = (
        PROCESSED_DIR
        / "interpolation"
        / "missing_messages.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    distance_step = 5

    # ==========================================
    # 1. Original geographic statistics
    # ==========================================

    original = con.execute(f"""
        SELECT
            grid_lat,
            grid_lon,

            SUM(received_messages)
                AS original_received,

            SUM(estimated_missing_messages)
                AS original_missing,

            SUM(expected_messages)
                AS original_expected,

            100.0 * SUM(received_messages)
                / NULLIF(SUM(expected_messages), 0)
                AS original_reception

        FROM read_parquet('{reception_path}')

        GROUP BY 1, 2

    """).df()

    # ==========================================
    # 2. Refined geographic aggregation
    # ==========================================

    grid = con.execute(f"""
        WITH interpolated_gaps AS (

            SELECT DISTINCT
                mmsi,
                gap_start,
                gap_end

            FROM read_parquet('{missing_path}')

        ),

        received AS (

            SELECT

                r.grid_lat,
                r.grid_lon,
                r.mmsi,

                1 AS received,

                CASE

                    WHEN g.mmsi IS NULL

                    THEN r.estimated_missing_messages

                    ELSE 0

                END AS missing,

                0 AS interpolated_missing,

                CASE

                    WHEN g.mmsi IS NULL

                    THEN r.estimated_missing_messages

                    ELSE 0

                END AS unresolved_missing

            FROM read_parquet('{reception_path}') r

            LEFT JOIN interpolated_gaps g

                ON r.mmsi = g.mmsi

                AND r.previous_timestamp = g.gap_start

                AND r.timestamp = g.gap_end

        ),

        interpolated AS (

            SELECT

                grid_lat,
                grid_lon,
                mmsi,

                0 AS received,

                1 AS missing,

                1 AS interpolated_missing,

                0 AS unresolved_missing

            FROM read_parquet('{missing_path}')

        ),

        combined AS (

            SELECT * FROM received

            UNION ALL

            SELECT * FROM interpolated

        ),

        aggregated AS (

            SELECT

                grid_lat,
                grid_lon,

                COUNT(DISTINCT mmsi)
                    AS unique_vessels,

                SUM(received)
                    AS received,

                SUM(missing)
                    AS missing,

                SUM(interpolated_missing)
                    AS interpolated_missing,

                SUM(unresolved_missing)
                    AS unresolved_missing,

                SUM(received + missing)
                    AS expected

            FROM combined

            GROUP BY 1, 2

        )

        SELECT

            *,

            100.0 * received
                / NULLIF(expected, 0)
                AS reception_percent,

            2 * 3440.065 * ASIN(
                SQRT(
                    LEAST(
                        1.0,

                        POWER(
                            SIN(
                                RADIANS(
                                    grid_lat
                                    + {GRID_SIZE_DEG} / 2
                                    - {RECEIVER_LAT}
                                ) / 2
                            ),
                            2
                        )

                        +

                        COS(RADIANS({RECEIVER_LAT}))

                        * COS(
                            RADIANS(
                                grid_lat
                                + {GRID_SIZE_DEG} / 2
                            )
                        )

                        * POWER(
                            SIN(
                                RADIANS(
                                    grid_lon
                                    + {GRID_SIZE_DEG} / 2
                                    - {RECEIVER_LON}
                                ) / 2
                            ),
                            2
                        )
                    )
                )
            ) AS distance_nm

        FROM aggregated

    """).df()

    con.close()

    # ==========================================
    # 3. Validate message conservation
    # ==========================================

    original_missing = original[
        "original_missing"
    ].sum()

    refined_missing = grid["missing"].sum()

    original_received = original[
        "original_received"
    ].sum()

    refined_received = grid["received"].sum()

    print("\nMessage conservation check:")

    print(f"Original received: {original_received:,.0f}")
    print(f"Refined received:  {refined_received:,.0f}")

    print(f"Original missing:  {original_missing:,.0f}")
    print(f"Refined missing:   {refined_missing:,.0f}")

    if (
        not np.isclose(
            original_missing,
            refined_missing,
            rtol=0,
            atol=0.01
        )
        or not np.isclose(
            original_received,
            refined_received,
            rtol=0,
            atol=0.01
        )
    ):

        raise ValueError(
            "Message counts do not match. "
            "Check interpolation before continuing."
        )

    print("Message conservation check passed!")

    # ==========================================
    # 4. Merge original and refined statistics
    # ==========================================

    grid = grid.merge(
        original,
        on=["grid_lat", "grid_lon"],
        how="left"
    )

    grid["reception_change"] = (
        grid["reception_percent"]
        - grid["original_reception"]
    )

    grid["distance_band"] = (
        np.floor(
            grid["distance_nm"] / distance_step
        ) * distance_step
    )

    grid["unresolved_percent"] = (

        100.0 * grid["unresolved_missing"]

        / grid["expected"].replace(0, np.nan)

    )

    # ==========================================
    # 5. Select eligible geographic cells
    # ==========================================

    eligible = grid[

        (grid["received"] >= MIN_GRID_OBSERVATIONS)

        & (grid["unique_vessels"] >= 5)

    ].copy()

    if eligible.empty:

        print("No eligible geographic cells.")
        return

    print(
        f"\nEligible geographic cells: "
        f"{len(eligible):,}"
    )

    # ==========================================
    # 6. Calculate distance baseline
    # ==========================================

    baseline = eligible.groupby(
        "distance_band"
    ).agg(

        received=("received", "sum"),

        expected=("expected", "sum"),

        cells=("reception_percent", "size")

    ).reset_index()

    baseline["baseline_reception"] = (

        100.0 * baseline["received"]

        / baseline["expected"]

    )

    # Require enough geographic cells per band

    baseline = baseline[
        baseline["cells"] >= 10
    ].copy()

    eligible = eligible.merge(

        baseline[
            [
                "distance_band",
                "baseline_reception"
            ]
        ],

        on="distance_band",

        how="left"

    )

    eligible["reception_residual"] = (

        eligible["reception_percent"]

        - eligible["baseline_reception"]

    )

    # ==========================================
    # 7. Identify distance-adjusted anomalies
    # ==========================================

    valid_residuals = eligible[
        "reception_residual"
    ].dropna()

    if valid_residuals.empty:

        print("Insufficient distance baseline data.")
        return

    threshold = min(
        0.0,
        float(
            valid_residuals.quantile(
                ANOMALY_PERCENTILE
            )
        )
    )

    eligible["is_adjusted_anomaly"] = (

        (eligible["reception_residual"] <= threshold)

        & (eligible["reception_residual"] < 0)

    )

    anomalies = eligible[
        eligible["is_adjusted_anomaly"]
    ].copy()

    print(
        f"\nDistance-adjusted anomaly threshold: "
        f"{threshold:.2f} percentage points"
    )

    print(
        f"Distance-adjusted anomalies: "
        f"{len(anomalies):,}"
    )

    # ==========================================
    # 8. Save statistical tables
    # ==========================================

    grid.to_csv(
        TABLES_DIR
        / "interpolated_grid_all.csv",
        index=False
    )

    eligible.to_csv(
        TABLES_DIR
        / "interpolated_grid_statistics.csv",
        index=False
    )

    baseline.to_csv(
        TABLES_DIR
        / "distance_baseline.csv",
        index=False
    )

    anomalies.to_csv(
        TABLES_DIR
        / "distance_adjusted_anomalies.csv",
        index=False
    )

    # ==========================================
    # 9. Statistical plots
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

    # Original versus interpolated reception

    plt.figure(figsize=(8, 8))

    plt.scatter(

        eligible["original_reception"],

        eligible["reception_percent"],

        s=8,
        alpha=0.25,
        color="steelblue"

    )

    plt.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="black",
        label="No change"
    )

    plt.xlabel("Original reception (%)")
    plt.ylabel("Interpolation-adjusted reception (%)")

    plt.title(
        "Effect of Trajectory Interpolation "
        "on Geographic Reception"
    )

    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.legend()

    save_figure(
        "24_original_vs_interpolated.png"
    )

    # Distribution of reception changes

    plt.figure(figsize=(10, 6))

    plt.hist(

        eligible["reception_change"].dropna(),

        bins=60,
        color="steelblue",
        edgecolor="white"

    )

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel(
        "Reception change (percentage points)"
    )

    plt.ylabel("Number of geographic cells")

    plt.title(
        "Geographic Reception Changes "
        "after Interpolation"
    )

    save_figure(
        "25_interpolation_reception_change.png"
    )

    # Reception versus distance baseline

    plt.figure(figsize=(12, 6))

    plt.scatter(

        eligible["distance_nm"],

        eligible["reception_percent"],

        color="steelblue",
        alpha=0.15,
        s=8,
        label="Geographic cells"

    )

    plt.scatter(

        anomalies["distance_nm"],

        anomalies["reception_percent"],

        color="red",
        alpha=0.5,
        s=12,
        label="Distance-adjusted anomalies"

    )

    plt.scatter(

        baseline["distance_band"]
        + distance_step / 2,

        baseline["baseline_reception"],

        color="black",
        s=30,
        label="Distance baseline"

    )

    plt.xlabel("Distance from receiver (NM)")
    plt.ylabel("Estimated reception (%)")

    plt.title(
        "Distance-Adjusted AIS Reception Anomalies"
    )

    plt.legend()

    save_figure(
        "26_distance_adjusted_anomalies.png"
    )

    # Residual distribution

    plt.figure(figsize=(10, 6))

    plt.hist(

        valid_residuals,

        bins=60,
        color="steelblue",
        edgecolor="white"

    )

    plt.axvline(

        threshold,

        color="red",
        linestyle="--",

        label=f"Anomaly threshold: {threshold:.2f} pp"

    )

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel(
        "Reception residual (percentage points)"
    )

    plt.ylabel("Number of geographic cells")

    plt.title(
        "Distribution of Distance-Adjusted Reception"
    )

    plt.legend()

    save_figure(
        "27_reception_residual_distribution.png"
    )

    # ==========================================
    # 10. Interactive map
    # ==========================================

    # Reuse your existing working MapTiler key

    MAPTILER_API_KEY = "MOy06ZR1q2qQIDN2wvJS"

    ais_map = folium.Map(

        location=[
            RECEIVER_LAT,
            RECEIVER_LON
        ],

        zoom_start=9,
        tiles=None,
        control_scale=True,
        prefer_canvas=True

    )

    folium.TileLayer(

        tiles=(
            "https://api.maptiler.com/maps/"
            "streets-v4/256/{z}/{x}/{y}.png"
            f"?key={MAPTILER_API_KEY}"
        ),

        attr=(
            "&copy; MapTiler "
            "&copy; OpenStreetMap contributors"
        ),

        name="Street map",
        overlay=False,
        show=True

    ).add_to(ais_map)

    folium.Marker(

        location=[
            RECEIVER_LAT,
            RECEIVER_LON
        ],

        tooltip="AIS receiver",

        popup="Provisional AIS receiver location"

    ).add_to(ais_map)

    # ==========================================
    # 11. Map layers
    # ==========================================

    refined_layer = folium.FeatureGroup(
        name="Interpolated reception (%)",
        show=True
    )

    residual_layer = folium.FeatureGroup(
        name="Distance-adjusted reception residual",
        show=False
    )

    anomaly_layer = folium.FeatureGroup(
        name="Distance-adjusted anomalies",
        show=False
    )

    change_layer = folium.FeatureGroup(
        name="Reception change after interpolation",
        show=False
    )

    uncertainty_layer = folium.FeatureGroup(
        name="Unresolved missing message share",
        show=False
    )

    reception_colors = cm.LinearColormap(

        [
            "#a50026",
            "#f46d43",
            "#fee08b",
            "#a6d96a",
            "#006837"
        ],

        vmin=0,
        vmax=100,

        caption="Interpolated reception (%)"

    )

    residual_colors = cm.LinearColormap(

        [
            "#b2182b",
            "#f7f7f7",
            "#2166ac"
        ],

        vmin=-50,
        vmax=50

    )

    change_colors = cm.LinearColormap(

        [
            "#b2182b",
            "#f7f7f7",
            "#2166ac"
        ],

        vmin=-30,
        vmax=30

    )

    uncertainty_colors = cm.LinearColormap(

        [
            "#ffffcc",
            "#fd8d3c",
            "#800026"
        ],

        vmin=0,
        vmax=100

    )

    # ==========================================
    # 12. Build geographic features
    # ==========================================

    def safe_number(value):

        if np.isfinite(value):
            return round(float(value), 2)

        return None

    features = []

    for row in eligible.itertuples():

        lat = float(row.grid_lat)
        lon = float(row.grid_lon)

        features.append({

            "type": "Feature",

            "geometry": {

                "type": "Polygon",

                "coordinates": [[

                    [lon, lat],

                    [lon + GRID_SIZE_DEG, lat],

                    [
                        lon + GRID_SIZE_DEG,
                        lat + GRID_SIZE_DEG
                    ],

                    [lon, lat + GRID_SIZE_DEG],

                    [lon, lat]

                ]]

            },

            "properties": {

                "original": safe_number(
                    row.original_reception
                ),

                "refined": safe_number(
                    row.reception_percent
                ),

                "baseline": safe_number(
                    row.baseline_reception
                ),

                "residual": safe_number(
                    row.reception_residual
                ),

                "change": safe_number(
                    row.reception_change
                ),

                "distance": safe_number(
                    row.distance_nm
                ),

                "received": int(row.received),

                "missing": int(row.missing),

                "interpolated": int(
                    row.interpolated_missing
                ),

                "unresolved": int(
                    row.unresolved_missing
                ),

                "unresolved_percent": safe_number(
                    row.unresolved_percent
                ),

                "vessels": int(
                    row.unique_vessels
                ),

                "anomaly": bool(
                    row.is_adjusted_anomaly
                )

            }

        })

    # ==========================================
    # 13. Add geographic layers
    # ==========================================

    def add_layer(
        layer,
        selected_features,
        color_function
    ):

        if not selected_features:
            return

        folium.GeoJson(

            {
                "type": "FeatureCollection",
                "features": selected_features
            },

            style_function=lambda feature: {

                "fillColor": color_function(
                    feature["properties"]
                ),

                "color": "#555555",

                "weight": 0.25,

                "fillOpacity": 0.75

            },

            highlight_function=lambda feature: {

                "weight": 2,
                "color": "black"

            },

            tooltip=folium.GeoJsonTooltip(

                fields=[

                    "original",
                    "refined",
                    "baseline",
                    "residual",
                    "change",
                    "distance",
                    "received",
                    "missing",
                    "interpolated",
                    "unresolved",
                    "vessels"

                ],

                aliases=[

                    "Original reception (%):",
                    "Refined reception (%):",
                    "Distance baseline (%):",
                    "Reception residual (pp):",
                    "Reception change (pp):",
                    "Distance (NM):",
                    "Received messages:",
                    "Estimated missing:",
                    "Interpolated missing:",
                    "Unresolved missing:",
                    "Unique vessels:"

                ],

                localize=True,
                sticky=True

            )

        ).add_to(layer)

    add_layer(

        refined_layer,

        features,

        lambda p: reception_colors(
            p["refined"]
        )

    )

    add_layer(

        residual_layer,

        [
            f for f in features
            if f["properties"]["residual"] is not None
        ],

        lambda p: residual_colors(
            p["residual"]
        )

    )

    add_layer(

        anomaly_layer,

        [
            f for f in features
            if f["properties"]["anomaly"]
        ],

        lambda p: "#d73027"

    )

    add_layer(

        change_layer,

        [
            f for f in features
            if f["properties"]["change"] is not None
        ],

        lambda p: change_colors(
            p["change"]
        )

    )

    add_layer(

        uncertainty_layer,

        features,

        lambda p: uncertainty_colors(
            p["unresolved_percent"]
        )

    )

    for layer in [

        refined_layer,
        residual_layer,
        anomaly_layer,
        change_layer,
        uncertainty_layer

    ]:

        layer.add_to(ais_map)

    reception_colors.add_to(ais_map)

    folium.LayerControl(
        collapsed=False
    ).add_to(ais_map)

    map_path = (
        MAPS_DIR
        / "ais_refined_geographic_analysis.html"
    )

    ais_map.save(str(map_path))

    print(f"\nSaved map: {map_path}")

    # ==========================================
    # 14. Print final results
    # ==========================================

    print("\nLargest negative reception residuals:")

    print(

        anomalies.nsmallest(
            10,
            "reception_residual"
        )[

            [
                "grid_lat",
                "grid_lon",
                "distance_nm",
                "reception_percent",
                "baseline_reception",
                "reception_residual",
                "received",
                "unique_vessels"
            ]

        ].round(2).to_string(index=False)

    )

    print("\nSpatial refinement complete!")
