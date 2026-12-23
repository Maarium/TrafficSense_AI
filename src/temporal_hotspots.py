import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed"
REPORTS = ROOT / "reports/spatial"
FIGURES = ROOT / "results/figures/spatial"

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

GRID_SIZE = 1000
MIN_CURRENT = 10
MIN_INCREASE = 5
GROWTH_RATIO = 1.5

print("=" * 70)
print("TRAFFICSENSE AI - TEMPORAL HOTSPOT MINING")
print("=" * 70)

df = pd.read_parquet(
    DATA / "collisions_cleaned.parquet",
    columns=[
        "collision_year",
        "geo_valid",
        "location_easting_osgr",
        "location_northing_osgr"
    ]
)

coordinates = [
    "location_easting_osgr",
    "location_northing_osgr"
]

valid = (
    df["geo_valid"].fillna(False)
    & np.isfinite(df[coordinates]).all(axis=1)
)

df = df.loc[valid].copy()

# Assign each collision to a fixed 1 km grid cell.

df["grid_e"] = np.floor(
    df["location_easting_osgr"] / GRID_SIZE
).astype(int)

df["grid_n"] = np.floor(
    df["location_northing_osgr"] / GRID_SIZE
).astype(int)

counts = pd.crosstab(
    [df["grid_e"], df["grid_n"]],
    df["collision_year"]
)

counts = counts.reindex(
    columns=range(2021, 2026),
    fill_value=0
)

counts.columns = [
    f"count_{year}"
    for year in range(2021, 2026)
]

grid = counts.reset_index()

grid["cell_id"] = (
    grid["grid_e"].astype(str)
    + "_"
    + grid["grid_n"].astype(str)
)

grid["baseline_average"] = grid[
    ["count_2021", "count_2022", "count_2023"]
].mean(axis=1)

print(f"Grid cells: {len(grid):,}")
print(f"Grid size: {GRID_SIZE} metres")

# Classify cells using the same historical baseline
# and fixed thresholds in both evaluation years.

def classify(current, baseline):

    increase = current - baseline

    elevated = (
        current.ge(MIN_CURRENT)
        & increase.ge(MIN_INCREASE)
    )

    newly_elevated = elevated & baseline.lt(3)

    emerging = (
        elevated
        & baseline.ge(3)
        & current.ge(baseline * GROWTH_RATIO)
    )

    declining = (
        baseline.ge(10)
        & current.le(baseline * 0.67)
        & (baseline - current).ge(5)
    )

    persistent = (
        baseline.ge(10)
        & current.ge(10)
    )

    return np.select(
        [
            newly_elevated,
            emerging,
            declining,
            persistent
        ],
        [
            "Newly elevated",
            "Emerging",
            "Declining",
            "Persistent high count"
        ],
        default="Other"
    )

for year in [2024, 2025]:

    current = grid[f"count_{year}"]
    baseline = grid["baseline_average"]

    grid[f"excess_{year}"] = (
        current - baseline
    )

    grid[f"growth_percentage_{year}"] = (
        (current - baseline)
        / baseline.replace(0, np.nan)
        * 100
    )

    grid[f"status_{year}"] = classify(
        current,
        baseline
    )

    grid[f"alert_{year}"] = (
        grid[f"status_{year}"].isin(
            ["Emerging", "Newly elevated"]
        )
    )

# Evaluate only locations observed by the end of 2024.

historically_observed = grid[[
    "count_2021",
    "count_2022",
    "count_2023",
    "count_2024"
]].sum(axis=1).gt(0)

alerts_2024 = (
    historically_observed
    & grid["alert_2024"]
)

still_elevated = (
    alerts_2024
    & grid["alert_2025"]
)

comparison_cells = (
    historically_observed
    & ~grid["alert_2024"]
)

comparison_elevated = (
    comparison_cells
    & grid["alert_2025"]
)

alert_count = int(alerts_2024.sum())
confirmed_count = int(still_elevated.sum())

persistence_rate = (
    confirmed_count / alert_count
    if alert_count
    else np.nan
)

comparison_count = int(comparison_cells.sum())

comparison_rate = (
    comparison_elevated.sum() / comparison_count
    if comparison_count
    else np.nan
)

# Convert grid-cell centers to geographic coordinates.

transformer = Transformer.from_crs(
    "EPSG:27700",
    "EPSG:4326",
    always_xy=True
)

grid["easting"] = (
    grid["grid_e"] + 0.5
) * GRID_SIZE

grid["northing"] = (
    grid["grid_n"] + 0.5
) * GRID_SIZE

longitude, latitude = transformer.transform(
    grid["easting"].to_numpy(),
    grid["northing"].to_numpy()
)

grid["longitude"] = longitude
grid["latitude"] = latitude

grid = grid.sort_values(
    "excess_2025",
    ascending=False
)

grid.to_csv(
    REPORTS / "temporal_hotspot_cells.csv",
    index=False
)

latest = grid.loc[grid["alert_2025"]].copy()

latest.to_csv(
    REPORTS / "emerging_hotspots_2025.csv",
    index=False
)

grid.loc[grid["status_2025"].eq(
    "Persistent high count"
)].to_csv(
    REPORTS / "persistent_hotspots_2025.csv",
    index=False
)

grid.loc[grid["status_2025"].eq(
    "Declining"
)].to_csv(
    REPORTS / "declining_hotspots_2025.csv",
    index=False
)

summary = pd.DataFrame([{
    "grid_size_metres": GRID_SIZE,
    "total_grid_cells": len(grid),
    "historically_observed_cells": int(
        historically_observed.sum()
    ),
    "alerts_2024": alert_count,
    "alerts_still_elevated_2025": confirmed_count,
    "persistence_rate": persistence_rate,
    "comparison_cells": comparison_count,
    "comparison_elevated_2025": int(
        comparison_elevated.sum()
    ),
    "comparison_rate": comparison_rate,
    "emerging_and_new_alerts_2025": len(latest)
}])

summary.to_csv(
    REPORTS / "temporal_validation.csv",
    index=False
)

print("\n2024 HOTSPOT DISCOVERY")
print(grid["status_2024"].value_counts().to_string())

print("\n2025 HOTSPOT DISCOVERY")
print(grid["status_2025"].value_counts().to_string())

print("\nTEMPORAL EVALUATION")
print(f"2024 alerts: {alert_count:,}")
print(f"Still elevated in 2025: {confirmed_count:,}")
print(f"Alert persistence rate: {persistence_rate:.2%}")
print(f"Comparison group rate: {comparison_rate:.2%}")

print("\nTOP 15 EMERGING OR NEWLY ELEVATED CELLS")

print(
    latest[[
        "cell_id",
        "baseline_average",
        "count_2024",
        "count_2025",
        "excess_2025",
        "status_2025"
    ]].head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# Status distribution chart.

status_counts = (
    grid.loc[
        grid["status_2025"].ne("Other"),
        "status_2025"
    ]
    .value_counts()
)

if not status_counts.empty:

    plt.figure(figsize=(12, 7))

    status_counts.plot(
        kind="bar",
        color="#287D8E"
    )

    plt.title("Collision Hotspot Evolution in 2025")
    plt.ylabel("Number of grid cells")
    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "hotspot_status_distribution.png",
        dpi=180
    )

    plt.close()

# Temporal evaluation chart.

if np.isfinite([persistence_rate, comparison_rate]).all():

    plt.figure(figsize=(9, 6))

    plt.bar(
        ["2024 flagged cells", "Other observed cells"],
        [persistence_rate * 100, comparison_rate * 100],
        color=["#0D9488", "#64748B"]
    )

    plt.ylabel("Elevated in 2025 (%)")
    plt.title("Temporal Persistence of Collision Alerts")
    plt.ylim(0, 100)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "hotspot_temporal_validation.png",
        dpi=180
    )

    plt.close()

print("\nTEMPORAL HOTSPOT MINING COMPLETED")
