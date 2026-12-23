import os
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "datasets/processed"
OUTPUT = DATA / "spatial"
REPORTS = ROOT / "reports/spatial"
FIGURES = ROOT / "results/figures/spatial"

for folder in [OUTPUT, REPORTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

EPS = float(os.getenv("DBSCAN_EPS", "150"))
MIN_SAMPLES = 10

print("=" * 70)
print("TRAFFICSENSE AI - DBSCAN SPATIAL CLUSTERING")
print("=" * 70)

# 1. Load geographical collision records

columns = [
    "collision_index",
    "collision_year",
    "collision_severity",
    "latitude",
    "longitude",
    "location_easting_osgr",
    "location_northing_osgr",
    "geo_valid"
]

df = pd.read_parquet(
    DATA / "collisions_cleaned.parquet",
    columns=columns
)

coordinate_columns = [
    "location_easting_osgr",
    "location_northing_osgr"
]

valid = (
    df["geo_valid"].fillna(False)
    & np.isfinite(df[coordinate_columns]).all(axis=1)
)

geo = df.loc[valid].copy()

geo["severe"] = geo["collision_severity"].isin([1, 2])

print(f"Original collisions: {len(df):,}")
print(f"Usable spatial records: {len(geo):,}")
print(f"Excluded coordinates: {(~valid).sum():,}")

coordinates = geo[coordinate_columns].to_numpy(
    dtype="float64"
)

# 2. Compress duplicate geographical coordinates

unique_coordinates, inverse, weights = np.unique(
    coordinates,
    axis=0,
    return_inverse=True,
    return_counts=True
)

inverse = inverse.ravel()

print(f"Unique coordinate pairs: {len(unique_coordinates):,}")
print(f"Epsilon: {EPS} metres")
print(f"Minimum samples: {MIN_SAMPLES}")

# 3. Check neighborhood memory requirements

tree = KDTree(unique_coordinates)

estimated_neighbors = 0

for start in range(0, len(unique_coordinates), 20000):

    batch = unique_coordinates[start:start + 20000]

    estimated_neighbors += int(
        tree.query_radius(
            batch,
            r=EPS,
            count_only=True
        ).sum()
    )

print(f"Estimated neighbor entries: {estimated_neighbors:,}")

del tree

if estimated_neighbors > 25_000_000:

    raise SystemExit(
        "Memory safeguard triggered. "
        "Try DBSCAN_EPS=100."
    )

# 4. Execute DBSCAN

print("\nRUNNING DBSCAN", flush=True)

start = time.perf_counter()

model = DBSCAN(
    eps=EPS,
    min_samples=MIN_SAMPLES,
    metric="euclidean",
    algorithm="kd_tree",
    n_jobs=2
)

model.fit(
    unique_coordinates,
    sample_weight=weights
)

geo["cluster_id"] = model.labels_[inverse]

elapsed = time.perf_counter() - start

clustered = geo["cluster_id"].ne(-1)

cluster_count = geo.loc[
    clustered, "cluster_id"
].nunique()

noise_count = int((~clustered).sum())

print("\nCLUSTERING RESULTS")
print(f"Clusters discovered: {cluster_count:,}")
print(f"Clustered collisions: {clustered.sum():,}")
print(f"Noise collisions: {noise_count:,}")
print(f"Cluster coverage: {clustered.mean():.2%}")
print(f"Execution time: {elapsed:.3f} seconds")

# 5. Generate cluster statistics

clusters = (
    geo.loc[clustered]
    .groupby("cluster_id")
    .agg(
        collision_count=("collision_index", "size"),
        severe_collisions=("severe", "sum"),
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        easting=("location_easting_osgr", "mean"),
        northing=("location_northing_osgr", "mean")
    )
    .reset_index()
)

clusters["severe_percentage"] = (
    clusters["severe_collisions"]
    / clusters["collision_count"] * 100
)

clusters = clusters.sort_values(
    "collision_count",
    ascending=False
)

clusters["hotspot_rank"] = np.arange(
    1, len(clusters) + 1
)

# 6. Save analytical reports

clusters.to_csv(
    REPORTS / "dbscan_clusters.csv",
    index=False
)

geo.to_parquet(
    OUTPUT / "dbscan_collision_clusters.parquet",
    index=False
)

summary = pd.DataFrame([{
    "epsilon_metres": EPS,
    "minimum_samples": MIN_SAMPLES,
    "original_records": len(df),
    "usable_spatial_records": len(geo),
    "unique_coordinates": len(unique_coordinates),
    "clusters_discovered": cluster_count,
    "clustered_collisions": int(clustered.sum()),
    "noise_collisions": noise_count,
    "cluster_coverage": float(clustered.mean()),
    "execution_seconds": elapsed
}])

summary.to_csv(
    REPORTS / "dbscan_summary.csv",
    index=False
)

# 7. Generate geographical visualization

fig, ax = plt.subplots(figsize=(12, 14))

noise = geo.loc[~clustered]
points = geo.loc[clustered]

ax.scatter(
    noise["location_easting_osgr"],
    noise["location_northing_osgr"],
    s=0.5,
    color="#94a3b8",
    alpha=0.25,
    label="Noise"
)

ax.scatter(
    points["location_easting_osgr"],
    points["location_northing_osgr"],
    c=points["cluster_id"] % 20,
    cmap="tab20",
    s=1.5,
    alpha=0.7,
    label="Clustered collisions"
)

ax.set_title("TrafficSense AI - DBSCAN Collision Clusters")
ax.set_xlabel("British National Grid Easting (m)")
ax.set_ylabel("British National Grid Northing (m)")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()

plt.savefig(
    FIGURES / "dbscan_spatial_clusters.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()

# 8. Visualize largest clusters

if not clusters.empty:

    top = clusters.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        top["cluster_id"].astype(str),
        top["collision_count"],
        color="#0D9488"
    )

    ax.set_title("Top 15 Collision Clusters")
    ax.set_xlabel("Number of reported collisions")
    ax.set_ylabel("Cluster ID")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "top_15_collision_clusters.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

print("\nTOP 10 COLLISION CLUSTERS")

print(
    clusters.head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nDBSCAN CLUSTERING COMPLETED")
