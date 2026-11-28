
import duckdb
import numpy as np
import folium
import branca.colormap as cm
import matplotlib.pyplot as plt

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    MAPS_DIR,
    TABLES_DIR,
    RECEIVER_LAT,
    RECEIVER_LON,
    GRID_SIZE_DEG,
    ANOMALY_PERCENTILE,
    MIN_GRID_OBSERVATIONS
)


def generate_geospatial_analysis():

    print("\nGenerating geospatial analysis...")

    input_path = (
        PROCESSED_DIR
        / "reception"
        / "ais_reception.parquet"
    ).as_posix()

    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")

    # ==========================================
    # 1. Aggregate statistics by geographic cell
    # ==========================================

    grid = con.execute(f"""
        SELECT

            grid_lat,
            grid_lon,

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

            AVG(previous_speed)
                AS mean_speed,

            AVG(interval_sec)
                AS mean_interval,

            AVG(excess_interval_sec)
                AS mean_excess,

            MEDIAN(excess_interval_sec)
                AS median_excess

        FROM read_parquet('{input_path}')

        WHERE grid_lat BETWEEN -90 AND 90
            AND grid_lon BETWEEN -180 AND 180

        GROUP BY grid_lat, grid_lon

        HAVING COUNT(*) >= {MIN_GRID_OBSERVATIONS}

        ORDER BY grid_lat, grid_lon

    """).df()

    con.close()

    if grid.empty:

        print("No eligible geographic grid cells.")
        return

    print(f"\nEligible grid cells: {len(grid):,}")

    # ==========================================
    # 2. Identify lowest reception cells
    # ==========================================

    anomaly_threshold = grid[
        "reception_percent"
    ].quantile(ANOMALY_PERCENTILE)

    grid["is_anomaly"] = (
        grid["reception_percent"]
        <= anomaly_threshold
    )

    anomalies = grid[
        grid["is_anomaly"]
    ].copy()

    normal = grid[
        ~grid["is_anomaly"]
    ].copy()

    print(
        f"Anomaly threshold: "
        f"{anomaly_threshold:.2f}%"
    )

    print(
        f"Anomalous grid cells: "
        f"{len(anomalies):,}"
    )

    grid.to_csv(
        TABLES_DIR / "geographic_grid_statistics.csv",
        index=False
    )

    anomalies.to_csv(
        TABLES_DIR / "geographic_anomalies.csv",
        index=False
    )

    # ==========================================
    # 3. Compare anomaly and normal cells
    # ==========================================

    comparison = grid.groupby(
        "is_anomaly"
    ).agg(

        grid_cells=(
            "reception_percent", "size"
        ),

        mean_reception=(
            "reception_percent", "mean"
        ),

        mean_distance=(
            "mean_distance", "mean"
        ),

        mean_speed=(
            "mean_speed", "mean"
        ),

        mean_excess=(
            "mean_excess", "mean"
        ),

        total_observations=(
            "observations", "sum"
        )

    ).reset_index()

    comparison.to_csv(
        TABLES_DIR / "anomaly_comparison.csv",
        index=False
    )

    print("\nAnomaly comparison:")
    print(
        comparison.round(2).to_string(
            index=False
        )
    )

   
    # ==========================================
    # 4. Create interactive geographic map
    # ==========================================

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

    # MapTiler street map
    folium.TileLayer(
        tiles=(
            "https://api.maptiler.com/maps/"
            "streets-v4/256/{z}/{x}/{y}.png"
            f"?key={MAPTILER_API_KEY}"
        ),
        attr="&copy; MapTiler &copy; OpenStreetMap contributors",
        name="Street map",
        overlay=False,
        show=True,
        max_zoom=19
    ).add_to(ais_map)

    # MapTiler satellite map
    folium.TileLayer(
        tiles=(
            "https://api.maptiler.com/maps/"
            "satellite/256/{z}/{x}/{y}.jpg"
            f"?key={MAPTILER_API_KEY}"
        ),
        attr="&copy; MapTiler &copy; imagery providers",
        name="Satellite map",
        overlay=False,
        show=False,
        max_zoom=19
    ).add_to(ais_map)


    # ==========================================
    # 5. Create selectable map layers
    # ==========================================

    reception_layer = folium.FeatureGroup(
        name="Estimated reception (%)",
        show=True
    )

    anomaly_layer = folium.FeatureGroup(
        name="Lowest 10% reception cells",
        show=False
    )

    excess_layer = folium.FeatureGroup(
        name="Mean excess interval (seconds)",
        show=False
    )

    density_layer = folium.FeatureGroup(
        name="Observation density",
        show=False
    )

    vessels_layer = folium.FeatureGroup(
        name="Unique vessels",
        show=False
    )

    # ==========================================
    # 6. Color scales
    # ==========================================

    reception_colors = cm.LinearColormap(
        colors=[
            "#a50026",
            "#f46d43",
            "#fee08b",
            "#a6d96a",
            "#006837"
        ],
        vmin=0,
        vmax=100,
        caption="Estimated AIS reception (%)"
    )

    max_excess = max(
        1,
        float(grid["mean_excess"].quantile(0.95))
    )

    excess_colors = cm.LinearColormap(
        colors=[
            "#ffffcc",
            "#fd8d3c",
            "#800026"
        ],
        vmin=0,
        vmax=max_excess
    )

    density_colors = cm.LinearColormap(
        colors=[
            "#eff3ff",
            "#6baed6",
            "#08306b"
        ],
        vmin=0,
        vmax=max(
            1,
            float(
                np.log10(
                    grid["observations"].max()
                )
            )
        )
    )

    vessel_colors = cm.LinearColormap(
        colors=[
            "#f2f0f7",
            "#9e9ac8",
            "#54278f"
        ],
        vmin=0,
        vmax=max(
            1,
            float(
                np.log10(
                    grid["unique_vessels"].max()
                )
            )
        )
    )

    # ==========================================
    # 7. Prepare geographic features
    # ==========================================

    features = []

    for row in grid.itertuples():

        lat = float(row.grid_lat)
        lon = float(row.grid_lon)

        polygon = [

            [lon, lat],

            [lon + GRID_SIZE_DEG, lat],

            [
                lon + GRID_SIZE_DEG,
                lat + GRID_SIZE_DEG
            ],

            [lon, lat + GRID_SIZE_DEG],

            [lon, lat]
        ]

        features.append({

            "type": "Feature",

            "geometry": {
                "type": "Polygon",
                "coordinates": [polygon]
            },

            "properties": {

                "reception": round(
                    float(row.reception_percent), 2
                ),

                "loss": round(
                    float(row.loss_percent), 2
                ),

                "observations": int(
                    row.observations
                ),

                "unique_vessels": int(
                    row.unique_vessels
                ),

                "missing": int(row.missing),

                "mean_distance": round(
                    float(row.mean_distance), 2
                ),

                "mean_excess": round(
                    float(row.mean_excess), 2
                ),

                "median_excess": round(
                    float(row.median_excess), 2
                ),

                "is_anomaly": bool(
                    row.is_anomaly
                )
            }
        })

    geojson_data = {
        "type": "FeatureCollection",
        "features": features
    }

    anomaly_geojson = {

        "type": "FeatureCollection",

        "features": [
            feature
            for feature in features
            if feature["properties"]["is_anomaly"]
        ]
    }

    # ==========================================
    # 8. Interactive cell information
    # ==========================================

    def create_tooltip():

        return folium.GeoJsonTooltip(

            fields=[
                "reception",
                "loss",
                "observations",
                "unique_vessels",
                "missing",
                "mean_distance",
                "mean_excess",
                "median_excess"
            ],

            aliases=[
                "Estimated reception (%):",
                "Estimated loss (%):",
                "Analyzed intervals:",
                "Unique vessels:",
                "Estimated missing messages:",
                "Mean distance (NM):",
                "Mean excess interval (s):",
                "Median excess interval (s):"
            ],

            localize=True,
            sticky=True
        )

    def add_geojson_layer(
        data,
        layer,
        color_function
    ):

        if not data["features"]:
            return

        folium.GeoJson(

            data,

            style_function=lambda feature: {

                "fillColor": color_function(
                    feature["properties"]
                ),

                "color": "#555555",

                "weight": 0.3,

                "fillOpacity": 0.75
            },

            highlight_function=lambda feature: {

                "weight": 2,
                "color": "black",
                "fillOpacity": 0.9
            },

            tooltip=create_tooltip()

        ).add_to(layer)

    # ==========================================
    # 9. Populate the five layers
    # ==========================================

    add_geojson_layer(
        geojson_data,
        reception_layer,
        lambda p: reception_colors(
            p["reception"]
        )
    )

    add_geojson_layer(
        anomaly_geojson,
        anomaly_layer,
        lambda p: "#d73027"
    )

    add_geojson_layer(
        geojson_data,
        excess_layer,
        lambda p: excess_colors(
            p["mean_excess"]
        )
    )

    add_geojson_layer(
        geojson_data,
        density_layer,
        lambda p: density_colors(
            np.log10(p["observations"])
        )
    )

    add_geojson_layer(
        geojson_data,
        vessels_layer,
        lambda p: vessel_colors(
            np.log10(p["unique_vessels"])
        )
    )

    for layer in [

        reception_layer,
        anomaly_layer,
        excess_layer,
        density_layer,
        vessels_layer

    ]:

        layer.add_to(ais_map)

    reception_colors.add_to(ais_map)

    # ==========================================
    # 10. Add distance reference circles
    # ==========================================

    distance_layer = folium.FeatureGroup(
        name="Distance reference circles",
        show=False
    )

    for distance_nm in [10, 25, 50, 100, 200]:

        folium.Circle(

            location=[
                RECEIVER_LAT,
                RECEIVER_LON
            ],

            radius=distance_nm * 1852,

            color="#555555",
            weight=1,
            fill=False,

            tooltip=f"{distance_nm} NM"

        ).add_to(distance_layer)

    distance_layer.add_to(ais_map)

    folium.LayerControl(
        collapsed=False
    ).add_to(ais_map)

    map_path = (
        MAPS_DIR / "ais_geographic_analysis.html"
    )

    ais_map.save(str(map_path))

    print(f"\nSaved interactive map: {map_path}")

    # ==========================================
    # 11. Statistical visualizations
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

    # Reception distribution across cells

    plt.figure(figsize=(10, 6))

    plt.hist(
        grid["reception_percent"],
        bins=40,
        color="steelblue",
        edgecolor="white"
    )

    plt.axvline(

        anomaly_threshold,

        color="red",
        linestyle="--",

        label=(
            f"10th percentile: "
            f"{anomaly_threshold:.2f}%"
        )
    )

    plt.xlabel("Estimated reception (%)")
    plt.ylabel("Number of geographic cells")

    plt.title(
        "Distribution of Geographic Cell Reception"
    )

    plt.legend()

    save_figure(
        "21_geographic_reception_distribution.png"
    )

    # Anomaly distance comparison

    if not normal.empty and not anomalies.empty:

        plt.figure(figsize=(8, 6))

        plt.boxplot(
            [
                normal["mean_distance"],
                anomalies["mean_distance"]
            ],
            showfliers=False
        )

        plt.xticks(
            [1, 2],
            ["Other cells", "Anomaly cells"]
        )

        plt.ylabel("Mean receiver distance (NM)")

        plt.title(
            "Distance Comparison of Geographic Anomalies"
        )

        save_figure(
            "22_anomaly_distance_comparison.png"
        )

    # Reception versus distance for grid cells

    plt.figure(figsize=(11, 6))

    plt.scatter(

        normal["mean_distance"],
        normal["reception_percent"],

        color="steelblue",
        alpha=0.35,
        s=10,

        label="Other cells"
    )

    plt.scatter(

        anomalies["mean_distance"],
        anomalies["reception_percent"],

        color="red",
        alpha=0.6,
        s=15,

        label="Anomaly cells"
    )

    plt.xlabel("Mean receiver distance (NM)")
    plt.ylabel("Estimated reception (%)")

    plt.title(
        "Geographic Reception Anomalies by Distance"
    )

    plt.legend()

    save_figure(
        "23_geographic_anomalies_by_distance.png"
    )

    # ==========================================
    # 12. Print final results
    # ==========================================

    print("\nTen lowest reception grid cells:")

    print(

        grid.nsmallest(
            10,
            "reception_percent"
        )[
            [
                "grid_lat",
                "grid_lon",
                "reception_percent",
                "observations",
                "unique_vessels",
                "mean_distance",
                "mean_excess"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nGeospatial analysis complete!")
