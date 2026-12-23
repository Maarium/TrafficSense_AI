import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed/mining"
OUTPUT = ROOT / "datasets/processed/anomaly"
REPORTS = ROOT / "reports/anomaly"
FIGURES = ROOT / "results/figures/anomaly"
MODELS = ROOT / "models"

for folder in [OUTPUT, REPORTS, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CALIBRATION_QUANTILE = 0.98

print("=" * 70)
print("TRAFFICSENSE AI - ISOLATION FOREST")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD EXISTING FEATURE-ENGINEERED DATA
# --------------------------------------------------

historical = pd.read_parquet(
    DATA / "association_train.parquet"
)

test = pd.read_parquet(
    DATA / "association_test.parquet"
).reset_index(drop=True)

train = historical.loc[
    historical["collision_year"].between(2021, 2023)
].reset_index(drop=True)

calibration = historical.loc[
    historical["collision_year"].eq(2024)
].reset_index(drop=True)

features = [
    "Weather",
    "Surface",
    "Lighting",
    "Road Type",
    "Area",
    "Speed Limit",
    "Time Period",
    "Day",
    "Season"
]

print(f"Training population: {len(train):,}")
print(f"Calibration records: {len(calibration):,}")
print(f"Evaluation records: {len(test):,}")
print(f"Input features: {len(features)}")

# --------------------------------------------------
# 2. ENCODE CATEGORICAL FEATURES
# --------------------------------------------------

def prepare(df):

    return (
        df[features]
        .astype("string")
        .fillna("Unavailable")
    )

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    dtype=np.float32
)

encoder.fit(prepare(train))

sample = train.sample(
    n=min(100000, len(train)),
    random_state=RANDOM_STATE
)

X_train = encoder.transform(
    prepare(sample)
)

X_calibration = encoder.transform(
    prepare(calibration)
)

X_test = encoder.transform(
    prepare(test)
)

print(f"Actual training sample: {len(X_train):,}")
print(f"Encoded features: {X_train.shape[1]}")

# --------------------------------------------------
# 3. TRAIN ISOLATION FOREST
# --------------------------------------------------

print("\nTRAINING ISOLATION FOREST", flush=True)

model = IsolationForest(
    n_estimators=150,
    max_samples=512,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=2
)

start = time.perf_counter()

model.fit(X_train)

training_time = time.perf_counter() - start

print(f"Training time: {training_time:.3f} seconds")

# --------------------------------------------------
# 4. CALIBRATE ANOMALY THRESHOLD USING 2024
# --------------------------------------------------

# Negate sklearn scores so higher means more unusual.

calibration_scores = -model.score_samples(
    X_calibration
)

threshold = float(
    np.quantile(
        calibration_scores,
        CALIBRATION_QUANTILE
    )
)

calibration_flags = calibration_scores > threshold

print("\nCALIBRATION RESULTS")
print(f"Anomaly threshold: {threshold:.6f}")
print(f"Flagged calibration records: {calibration_flags.sum():,}")
print(f"Calibration anomaly rate: {calibration_flags.mean():.2%}")

# --------------------------------------------------
# 5. SCORE THE 2025 DATASET
# --------------------------------------------------

print("\nDETECTING ANOMALIES IN 2025", flush=True)

start = time.perf_counter()

test_scores = -model.score_samples(X_test)

scoring_time = time.perf_counter() - start

test["anomaly_score"] = test_scores

test["is_anomaly"] = (
    test["anomaly_score"] > threshold
)

anomalies = test.loc[
    test["is_anomaly"]
].copy()

normal = test.loc[
    ~test["is_anomaly"]
].copy()

anomalies = anomalies.sort_values(
    "anomaly_score",
    ascending=False
)

print(f"Records evaluated: {len(test):,}")
print(f"Anomalies detected: {len(anomalies):,}")
print(f"Unflagged records: {len(normal):,}")
print(f"Anomaly rate: {test['is_anomaly'].mean():.2%}")
print(f"Scoring time: {scoring_time:.3f} seconds")

# --------------------------------------------------
# 6. COMPARE ANOMALIES WITH SEVERITY
# --------------------------------------------------

# Severity is used only for retrospective analysis,
# never as an anomaly model input.

overall_severe = test["severe_collision"].mean()

anomaly_severe = (
    anomalies["severe_collision"].mean()
    if len(anomalies) else np.nan
)

normal_severe = (
    normal["severe_collision"].mean()
    if len(normal) else np.nan
)

print("\nRETROSPECTIVE SEVERITY COMPARISON")

print(f"Overall severe proportion: {overall_severe:.2%}")
print(f"Flagged severe proportion: {anomaly_severe:.2%}")
print(f"Unflagged severe proportion: {normal_severe:.2%}")

# --------------------------------------------------
# 7. DISCOVER UNUSUAL CATEGORY PROFILES
# --------------------------------------------------

profiles = []

for feature in features:

    overall_counts = (
        test[feature]
        .astype("string")
        .fillna("Unavailable")
        .value_counts()
    )

    anomaly_counts = (
        anomalies[feature]
        .astype("string")
        .fillna("Unavailable")
        .value_counts()
    )

    for category, count in overall_counts.items():

        flagged_count = int(
            anomaly_counts.get(category, 0)
        )

        category_rate = flagged_count / count

        overall_rate = test["is_anomaly"].mean()

        profiles.append({
            "feature": feature,
            "category": category,
            "total_records": int(count),
            "anomaly_records": flagged_count,
            "anomaly_rate": category_rate,
            "relative_anomaly_rate": (
                category_rate / overall_rate
                if overall_rate > 0 else np.nan
            )
        })

profile_df = pd.DataFrame(profiles)

profile_df = profile_df.sort_values(
    "relative_anomaly_rate",
    ascending=False
)

profile_df.to_csv(
    REPORTS / "anomaly_feature_profiles.csv",
    index=False
)

# Exclude very small categories from the displayed ranking.

top_profiles = profile_df.loc[
    (profile_df["total_records"] >= 100)
    & (profile_df["anomaly_records"] >= 10)
].head(15)

print("\nTOP ANOMALY-ASSOCIATED CATEGORIES")

print(
    top_profiles.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# --------------------------------------------------
# 8. SAVE MODEL AND ANALYTICAL RESULTS
# --------------------------------------------------

joblib.dump(
    {
        "model": model,
        "encoder": encoder,
        "features": features,
        "threshold": threshold,
        "calibration_quantile": CALIBRATION_QUANTILE
    },
    MODELS / "isolation_forest.joblib"
)

test.to_parquet(
    OUTPUT / "scored_collisions_2025.parquet",
    index=False
)

anomalies.to_csv(
    REPORTS / "detected_anomalies_2025.csv",
    index=False
)

anomalies.head(100).to_csv(
    REPORTS / "top_100_anomalies.csv",
    index=False
)

summary = pd.DataFrame([{
    "training_population": len(train),
    "training_sample": len(X_train),
    "calibration_records": len(calibration),
    "evaluation_records": len(test),
    "encoded_features": X_train.shape[1],
    "number_of_trees": 150,
    "anomaly_threshold": threshold,
    "calibration_anomaly_rate": calibration_flags.mean(),
    "detected_anomalies": len(anomalies),
    "unflagged_records": len(normal),
    "anomaly_rate": test["is_anomaly"].mean(),
    "overall_severe_proportion": overall_severe,
    "anomaly_severe_proportion": anomaly_severe,
    "unflagged_severe_proportion": normal_severe,
    "training_seconds": training_time,
    "scoring_seconds": scoring_time
}])

summary.to_csv(
    REPORTS / "anomaly_summary.csv",
    index=False
)

# --------------------------------------------------
# 9. GENERATE VISUALIZATIONS
# --------------------------------------------------

plt.figure(figsize=(12, 7))

plt.hist(
    calibration_scores,
    bins=60,
    density=True,
    alpha=0.5,
    color="#64748B",
    label="2024 calibration"
)

plt.hist(
    test_scores,
    bins=60,
    density=True,
    alpha=0.5,
    color="#0D9488",
    label="2025 evaluation"
)

plt.axvline(
    threshold,
    color="#DC2626",
    linestyle="--",
    linewidth=2,
    label="Anomaly threshold"
)

plt.title("Distribution of Isolation Forest Anomaly Scores")
plt.xlabel("Anomaly score (higher = more unusual)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "anomaly_score_distribution.png",
    dpi=180
)

plt.close()

# Anomaly classification distribution

plt.figure(figsize=(9, 7))

plt.bar(
    ["Unflagged", "Anomalies"],
    [len(normal), len(anomalies)],
    color=["#0D9488", "#DC2626"]
)

plt.title("Detected Collision Anomalies in 2025")
plt.ylabel("Number of collisions")
plt.tight_layout()

plt.savefig(
    FIGURES / "anomaly_distribution.png",
    dpi=180
)

plt.close()

# Compare retrospective severity proportions

plt.figure(figsize=(10, 6))

plt.bar(
    ["Overall", "Flagged", "Unflagged"],
    [
        overall_severe * 100,
        anomaly_severe * 100,
        normal_severe * 100
    ],
    color=["#64748B", "#DC2626", "#0D9488"]
)

plt.title("Severe Collision Proportions by Anomaly Status")
plt.ylabel("Serious or fatal collisions (%)")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    FIGURES / "anomaly_severity_comparison.png",
    dpi=180
)

plt.close()

# Top anomaly-associated conditions

if not top_profiles.empty:

    plot_data = top_profiles.iloc[::-1]

    labels = (
        plot_data["feature"]
        + " = "
        + plot_data["category"]
    )

    plt.figure(figsize=(14, 9))

    plt.barh(
        labels,
        plot_data["relative_anomaly_rate"],
        color="#D97706"
    )

    plt.axvline(
        1,
        color="gray",
        linestyle="--"
    )

    plt.title("Categories Associated with Anomaly Flags")
    plt.xlabel("Relative anomaly rate")
    plt.tight_layout()

    plt.savefig(
        FIGURES / "anomaly_feature_profiles.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 10. DISPLAY EXAMPLE DISCOVERIES
# --------------------------------------------------

print("\nTOP 10 UNUSUAL COLLISION PROFILES")

print(
    anomalies[
        ["collision_index", *features, "anomaly_score"]
    ].head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\n" + "=" * 70)
print("ISOLATION FOREST COMPLETED")
print("=" * 70)

print(f"Model saved: {MODELS / 'isolation_forest.joblib'}")
print(f"Reports: {REPORTS}")
print(f"Charts: {FIGURES}")
