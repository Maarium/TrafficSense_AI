import folium
import pandas as pd

from pathlib import Path
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports/spatial"
MAPS = ROOT / "results/maps"

MAPS.mkdir(parents=True, exist_ok=True)

grid = pd.read_csv(
    REPORTS / "temporal_hotspot_cells.csv"
)

m = folium.Map(
    location=[54.5, -2.5],
    zoom_start=6,
    tiles="OpenStreetMap",
    control_scale=True
)

transformer = Transformer.from_crs(
    "EPSG:27700",
    "EPSG:4326",
    always_xy=True
)

colors = {
    "Emerging": "#dc2626",
    "Newly elevated": "#9333ea",
    "Persistent high count": "#d97706",
    "Declining": "#16a34a"
}

# Display up to 300 cells per category to keep
# browser rendering responsive.

for status, color in colors.items():

    layer = folium.FeatureGroup(
        name=status,
        show=status in ["Emerging", "Newly elevated"]
    )

    subset = grid[
        grid["status_2025"].eq(status)
    ].copy()

    if status == "Declining":
        subset = subset.sort_values("excess_2025")
    elif status == "Persistent high count":
        subset = subset.sort_values(
            "count_2025", ascending=False
        )
    else:
        subset = subset.sort_values(
            "excess_2025", ascending=False
        )

    for row in subset.head(300).itertuples():

        e = row.grid_e * 1000
        n = row.grid_n * 1000

        corners = [
            (e, n),
            (e + 1000, n),
            (e + 1000, n + 1000),
            (e, n + 1000)
        ]

        polygon = []

        for x, y in corners:

            lon, lat = transformer.transform(x, y)

            polygon.append([lat, lon])

        popup = f"""
        <b>TrafficSense AI</b><hr>
        Cell: {row.cell_id}<br>
        Status: {status}<br><br>
        2021: {row.count_2021}<br>
        2022: {row.count_2022}<br>
        2023: {row.count_2023}<br>
        2024: {row.count_2024}<br>
        2025: {row.count_2025}<br><br>
        Historical annual average:
        {row.baseline_average:.2f}<br>
        Change above baseline:
        {row.excess_2025:+.2f}
        """

        folium.Polygon(
            locations=polygon,
            color=color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.35,
            tooltip=(
                f"{status}: "
                f"{row.count_2025} collisions in 2025"
            ),
            popup=folium.Popup(popup, max_width=300)
        ).add_to(layer)

    layer.add_to(m)

    print(f"{status}: {min(len(subset), 300)} cells displayed")

# Add the largest DBSCAN spatial clusters.

cluster_file = REPORTS / "dbscan_clusters.csv"

if cluster_file.exists():

    clusters = pd.read_csv(cluster_file)

    layer = folium.FeatureGroup(
        name="DBSCAN collision clusters",
        show=False
    )

    for row in clusters.head(300).itertuples():

        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=6,
            color="#2563eb",
            fill=True,
            fill_opacity=0.7,
            tooltip=(
                f"Cluster {row.cluster_id}: "
                f"{row.collision_count:,} collisions"
            ),
            popup=folium.Popup(
                f"""
                <b>DBSCAN Cluster {row.cluster_id}</b>
                <hr>
                Collisions: {row.collision_count:,}<br>
                Serious or fatal:
                {row.severe_collisions:,}<br>
                Severe proportion:
                {row.severe_percentage:.2f}%
                """,
                max_width=300
            )
        ).add_to(layer)

    layer.add_to(m)

folium.LayerControl(
    collapsed=False
).add_to(m)

output = MAPS / "traffic_hotspot_intelligence.html"

m.save(str(output))

print("\nINTERACTIVE MAP CREATED")
print(output)
