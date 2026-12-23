import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
    roc_curve
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed/mining"
OUTPUT = ROOT / "datasets/processed/classification"
REPORTS = ROOT / "reports/classification"
FIGURES = ROOT / "results/figures/classification"
MODELS = ROOT / "models"

for folder in [OUTPUT, REPORTS, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

FEATURES = [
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

TARGET = "severe_collision"

print("=" * 70)
print("TRAFFICSENSE AI - SEVERITY CLASSIFICATION")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD AND SPLIT DATA CHRONOLOGICALLY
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

validation = historical.loc[
    historical["collision_year"].eq(2024)
].reset_index(drop=True)

splits = {
    "train": train,
    "validation": validation,
    "test": test
}

for name, frame in splits.items():

    assert len(frame) > 0
    assert frame["collision_index"].is_unique
    assert frame[TARGET].notna().all()
    assert frame[TARGET].isin([0, 1]).all()

    print(
        f"{name.upper()}: {len(frame):,} records | "
        f"Severe proportion: {frame[TARGET].mean():.2%}"
    )

assert train["collision_year"].max() < validation["collision_year"].min()
assert validation["collision_year"].max() < test["collision_year"].min()

assert set(train.collision_index).isdisjoint(
    validation.collision_index
)

assert set(train.collision_index).isdisjoint(
    test.collision_index
)

assert set(validation.collision_index).isdisjoint(
    test.collision_index
)

# --------------------------------------------------
# 2. PREPARE INPUT FEATURES
# --------------------------------------------------

def prepare(frame):

    return (
        frame[FEATURES]
        .astype("string")
        .fillna("Unavailable")
    )

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32
)

X_train = encoder.fit_transform(prepare(train))

X_val = encoder.transform(prepare(validation))

X_test = encoder.transform(prepare(test))

y_train = train[TARGET].astype(int).to_numpy()

y_val = validation[TARGET].astype(int).to_numpy()

y_test = test[TARGET].astype(int).to_numpy()

encoded_names = encoder.get_feature_names_out(FEATURES)

print(f"\nOriginal features: {len(FEATURES)}")
print(f"Encoded features: {len(encoded_names)}")

# --------------------------------------------------
# 3. DEFINE CLASSIFICATION MODELS
# --------------------------------------------------

classifiers = {

    "Dummy Classifier": DummyClassifier(
        strategy="prior"
    ),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=8,
        min_samples_leaf=100,
        class_weight="balanced",
        random_state=SEED
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=30,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=2
    )
}

file_names = {
    "Dummy Classifier": "dummy_classifier",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest"
}

# --------------------------------------------------
# 4. VALIDATION-BASED THRESHOLD SELECTION
# --------------------------------------------------

def select_threshold(y_true, scores):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        scores,
        drop_intermediate=False
    )

    valid = (
        np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    thresholds = thresholds[valid]

    balanced_scores = (
        tpr[valid] + 1 - fpr[valid]
    ) / 2

    best = np.flatnonzero(
        np.isclose(
            balanced_scores,
            balanced_scores.max()
        )
    )

    index = best[
        np.argmin(
            np.abs(thresholds[best] - 0.5)
        )
    ]

    return float(thresholds[index])

# --------------------------------------------------
# 5. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(
    model_name,
    split_name,
    y_true,
    scores,
    threshold
):

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, scores
        ),
        "average_precision": average_precision_score(
            y_true, scores
        ),
        "specificity": tn / (tn + fp),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }

# --------------------------------------------------
# 6. TRAIN AND VALIDATE ALL MODELS
# --------------------------------------------------

validation_results = []
test_results = []
trained_models = {}
thresholds = {}
training_times = {}
importance_rows = []

predictions = test[
    ["collision_index", "collision_year", TARGET]
].copy()

for name, model in classifiers.items():

    print("\n" + "-" * 70)
    print(f"TRAINING: {name}", flush=True)
    print("-" * 70)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    training_times[name] = elapsed

    val_scores = model.predict_proba(X_val)[:, 1]

    if name == "Dummy Classifier":
        threshold = 0.5
    else:
        threshold = select_threshold(
            y_val,
            val_scores
        )

    thresholds[name] = threshold

    trained_models[name] = model

    metrics = evaluate(
        name,
        "2024 validation",
        y_val,
        val_scores,
        threshold
    )

    metrics["training_seconds"] = elapsed

    validation_results.append(metrics)

    print(f"Training time: {elapsed:.3f} seconds")
    print(f"Selected threshold: {threshold:.4f}")
    print(f"Validation ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Validation AP: {metrics['average_precision']:.4f}")

validation_df = pd.DataFrame(validation_results)

validation_df.to_csv(
    REPORTS / "validation_metrics.csv",
    index=False
)

# Select between the two real classifiers using
# validation average precision, not test performance.

selected = (
    validation_df.loc[
        validation_df["model"].ne("Dummy Classifier")
    ]
    .sort_values(
        "average_precision",
        ascending=False
    )
    .iloc[0]["model"]
)

print(f"\nMODEL SELECTED ON 2024 VALIDATION: {selected}")

# --------------------------------------------------
# 7. FINAL TEMPORAL TESTING ON 2025
# --------------------------------------------------

roc_fig, roc_ax = plt.subplots(figsize=(10, 8))

pr_fig, pr_ax = plt.subplots(figsize=(10, 8))

for name, model in trained_models.items():

    slug = file_names[name]

    threshold = thresholds[name]

    start = time.perf_counter()

    scores = model.predict_proba(X_test)[:, 1]

    prediction_time = time.perf_counter() - start

    predicted = (scores >= threshold).astype(int)

    metrics = evaluate(
        name,
        "2025 test",
        y_test,
        scores,
        threshold
    )

    metrics["training_seconds"] = training_times[name]

    metrics["prediction_seconds"] = prediction_time

    test_results.append(metrics)

    predictions[f"{slug}_score"] = scores

    predictions[f"{slug}_prediction"] = predicted

    print("\n" + "=" * 70)
    print(f"2025 TEST RESULTS - {name}")
    print("=" * 70)

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "specificity"
    ]:
        print(f"{metric}: {metrics[metric]:.4f}")

    report = classification_report(
        y_test,
        predicted,
        labels=[0, 1],
        target_names=[
            "Slight",
            "Serious or fatal"
        ],
        zero_division=0
    )

    print("\n" + report)

    (REPORTS / f"{slug}_classification_report.txt").write_text(
        report
    )

    report_dict = classification_report(
        y_test,
        predicted,
        labels=[0, 1],
        target_names=[
            "Slight",
            "Serious or fatal"
        ],
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report_dict).T.to_csv(
        REPORTS / f"{slug}_classification_report.csv"
    )

    # Confusion matrix chart

    fig, ax = plt.subplots(figsize=(8, 7))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predicted,
        labels=[0, 1],
        display_labels=[
            "Slight",
            "Serious / Fatal"
        ],
        cmap="Blues",
        values_format=",d",
        ax=ax
    )

    ax.set_title(f"{name} - 2025 Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{slug}_confusion_matrix.png",
        dpi=180
    )

    plt.close(fig)

    # ROC and precision-recall curves

    RocCurveDisplay.from_predictions(
        y_test,
        scores,
        name=name,
        ax=roc_ax
    )

    PrecisionRecallDisplay.from_predictions(
        y_test,
        scores,
        name=name,
        ax=pr_ax
    )

    # Save trained model and its required encoder

    joblib.dump(
        {
            "model": model,
            "encoder": encoder,
            "features": FEATURES,
            "threshold": threshold,
            "model_name": name,
            "target": TARGET
        },
        MODELS / f"{slug}.joblib",
        compress=3
    )

    # Aggregate encoded feature importance
    # back to the nine original attributes.

    if hasattr(model, "feature_importances_"):

        raw = model.feature_importances_

        pd.DataFrame({
            "encoded_feature": encoded_names,
            "importance": raw
        }).sort_values(
            "importance",
            ascending=False
        ).to_csv(
            REPORTS / f"{slug}_encoded_importance.csv",
            index=False
        )

        offset = 0
        grouped = []

        for feature, categories in zip(
            FEATURES,
            encoder.categories_
        ):

            end = offset + len(categories)

            grouped.append({
                "model": name,
                "feature": feature,
                "importance": raw[offset:end].sum()
            })

            offset = end

        importance_rows.extend(grouped)

        importance_df = pd.DataFrame(grouped)

        importance_df = importance_df.sort_values(
            "importance",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            importance_df["feature"],
            importance_df["importance"],
            color="#0D9488"
        )

        ax.set_title(f"{name} - Feature Importance")

        ax.set_xlabel("Aggregated impurity importance")

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"{slug}_feature_importance.png",
            dpi=180
        )

        plt.close(fig)

# --------------------------------------------------
# 8. SAVE COMPARISON REPORTS
# --------------------------------------------------

results = pd.DataFrame(test_results)

results.to_csv(
    REPORTS / "model_comparison.csv",
    index=False
)

pd.DataFrame(importance_rows).to_csv(
    REPORTS / "feature_importance.csv",
    index=False
)

predictions.to_parquet(
    OUTPUT / "severity_predictions_2025.parquet",
    index=False
)

joblib.dump(
    {
        "model": trained_models[selected],
        "encoder": encoder,
        "features": FEATURES,
        "threshold": thresholds[selected],
        "model_name": selected,
        "target": TARGET
    },
    MODELS / "best_severity_model.joblib",
    compress=3
)

pd.DataFrame([{
    "selected_model": selected,
    "selection_metric": "validation_average_precision",
    "threshold_selection": "validation_balanced_accuracy",
    "training_records": len(train),
    "validation_records": len(validation),
    "test_records": len(test),
    "test_severe_baseline": y_test.mean(),
    "random_seed": SEED
}]).to_csv(
    REPORTS / "experiment_summary.csv",
    index=False
)

# --------------------------------------------------
# 9. SAVE ROC AND PRECISION-RECALL CHARTS
# --------------------------------------------------

roc_ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

roc_ax.set_title(
    "ROC Curve Comparison - 2025 Test Data"
)

roc_fig.tight_layout()

roc_fig.savefig(
    FIGURES / "roc_curve_comparison.png",
    dpi=180
)

plt.close(roc_fig)

pr_ax.axhline(
    y_test.mean(),
    color="gray",
    linestyle="--",
    label="Prevalence baseline"
)

pr_ax.legend()

pr_ax.set_title(
    "Precision-Recall Comparison - 2025 Test Data"
)

pr_fig.tight_layout()

pr_fig.savefig(
    FIGURES / "precision_recall_comparison.png",
    dpi=180
)

plt.close(pr_fig)

# --------------------------------------------------
# 10. MODEL PERFORMANCE COMPARISON CHART
# --------------------------------------------------

metrics_to_plot = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "average_precision"
]

ax = results.set_index("model")[
    metrics_to_plot
].T.plot(
    kind="bar",
    figsize=(15, 8),
    color=["#94A3B8", "#2563EB", "#0D9488"]
)

ax.set_title("TrafficSense AI - Classification Comparison")

ax.set_ylabel("Metric score")

ax.set_ylim(0, 1)

plt.xticks(rotation=25)

plt.tight_layout()

plt.savefig(
    FIGURES / "model_performance_comparison.png",
    dpi=180
)

plt.close()

# --------------------------------------------------
# 11. DECISION TREE EXPLAINABILITY
# --------------------------------------------------

tree = trained_models["Decision Tree"]

tree_rules = export_text(
    tree,
    feature_names=list(encoded_names),
    max_depth=5,
    decimals=3
)

(REPORTS / "decision_tree_rules.txt").write_text(
    tree_rules
)

fig, ax = plt.subplots(figsize=(24, 12))

plot_tree(
    tree,
    feature_names=list(encoded_names),
    class_names=[
        "Slight",
        "Serious or fatal"
    ],
    max_depth=3,
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax
)

ax.set_title("TrafficSense AI - Decision Tree Structure")

fig.tight_layout()

fig.savefig(
    FIGURES / "decision_tree_structure.png",
    dpi=180
)

plt.close(fig)

# --------------------------------------------------
# 12. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON - 2025")
print("=" * 70)

print(
    results[[
        "model",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "training_seconds"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(f"\nValidation-selected model: {selected}")

print(
    f"Selected decision threshold: "
    f"{thresholds[selected]:.4f}"
)

print("\nTOP FEATURE IMPORTANCES")

importance = pd.DataFrame(importance_rows)

print(
    importance.sort_values(
        ["model", "importance"],
        ascending=[True, False]
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 70)
print("SEVERITY CLASSIFICATION COMPLETED")
print("=" * 70)

print(f"Models: {MODELS}")
print(f"Reports: {REPORTS}")
print(f"Charts: {FIGURES}")
