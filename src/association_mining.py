import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from mlxtend.frequent_patterns import apriori, fpgrowth

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed/mining"
REPORTS = ROOT / "reports/association"
FIGURES = ROOT / "results/figures/association"

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MIN_SUPPORT = 0.005
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.20
MAX_LENGTH = 3
MIN_HOLDOUT_COUNT = 100

TARGET = "Severity=Serious or Fatal"

print("=" * 70)
print("TRAFFICSENSE AI - ASSOCIATION RULE MINING")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATA
# --------------------------------------------------

train = pd.read_parquet(
    DATA / "association_train.parquet"
)

test = pd.read_parquet(
    DATA / "association_test.parquet"
)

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

# --------------------------------------------------
# 2. TRANSACTION ENCODING
# --------------------------------------------------

def encode(df):

    blocks = []

    for feature in features:

        encoded = pd.get_dummies(
            df[feature],
            prefix=feature,
            prefix_sep="=",
            dtype=bool
        )

        blocks.append(encoded)

    transactions = pd.concat(blocks, axis=1)

    transactions[TARGET] = (
        df["severe_collision"].astype(bool)
    )

    return transactions

X_train = encode(train)

X_test = encode(test).reindex(
    columns=X_train.columns,
    fill_value=False
)

print(f"Discovery transactions: {len(X_train):,}")
print(f"Holdout transactions: {len(X_test):,}")
print(f"Transaction items: {X_train.shape[1]}")

train_baseline = float(X_train[TARGET].mean())
test_baseline = float(X_test[TARGET].mean())

print(f"Discovery severe baseline: {train_baseline:.2%}")
print(f"Holdout severe baseline: {test_baseline:.2%}")

# --------------------------------------------------
# 3. RUN APRIORI
# --------------------------------------------------

print("\nRUNNING APRIORI", flush=True)

start = time.perf_counter()

apriori_items = apriori(
    X_train,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LENGTH,
    low_memory=True
)

apriori_time = time.perf_counter() - start

print(f"Frequent itemsets: {len(apriori_items):,}")
print(f"Execution time: {apriori_time:.3f} seconds")

# --------------------------------------------------
# 4. RUN FP-GROWTH
# --------------------------------------------------

print("\nRUNNING FP-GROWTH", flush=True)

start = time.perf_counter()

fp_items = fpgrowth(
    X_train,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LENGTH
)

fp_time = time.perf_counter() - start

print(f"Frequent itemsets: {len(fp_items):,}")
print(f"Execution time: {fp_time:.3f} seconds")

# --------------------------------------------------
# 5. COMPARE FREQUENT ITEMSETS
# --------------------------------------------------

def support_lookup(df):

    return dict(
        zip(df["itemsets"], df["support"])
    )

ap_map = support_lookup(apriori_items)
fp_map = support_lookup(fp_items)

same_itemsets = set(ap_map) == set(fp_map)

same_support = same_itemsets and all(
    np.isclose(
        ap_map[item],
        fp_map[item],
        atol=1e-12,
        rtol=0
    )
    for item in ap_map
)

print("\nALGORITHM CONSISTENCY")
print(f"Same frequent itemsets: {same_itemsets}")
print(f"Same support values: {same_support}")

comparison = pd.DataFrame([
    {
        "algorithm": "Apriori",
        "frequent_itemsets": len(apriori_items),
        "execution_seconds": apriori_time
    },
    {
        "algorithm": "FP-Growth",
        "frequent_itemsets": len(fp_items),
        "execution_seconds": fp_time
    }
])

comparison.to_csv(
    REPORTS / "algorithm_comparison.csv",
    index=False
)

for name, frame in [
    ("apriori", apriori_items),
    ("fpgrowth", fp_items)
]:

    output = frame.copy()

    output["length"] = output["itemsets"].map(len)

    output["itemsets"] = output["itemsets"].map(
        lambda items: " | ".join(sorted(items))
    )

    output.sort_values(
        "support", ascending=False
    ).to_csv(
        REPORTS / f"{name}_frequent_itemsets.csv",
        index=False
    )

if not same_support:
    raise RuntimeError(
        "Algorithm results differ. Review before rule generation."
    )

# --------------------------------------------------
# 6. GENERATE TARGET-SPECIFIC RULES
# --------------------------------------------------

print("\nGENERATING SEVERE COLLISION RULES")

rules = []

for itemset, support in fp_map.items():

    if TARGET not in itemset or len(itemset) < 2:
        continue

    antecedent = itemset - frozenset([TARGET])

    antecedent_support = fp_map.get(antecedent)

    if not antecedent_support:
        continue

    confidence = support / antecedent_support
    lift = confidence / train_baseline

    if confidence < MIN_CONFIDENCE:
        continue

    if lift < MIN_LIFT:
        continue

    rules.append({
        "antecedent_items": sorted(antecedent),
        "antecedent": " AND ".join(sorted(antecedent)),
        "consequent": "Serious or Fatal",
        "train_support": support,
        "train_confidence": confidence,
        "train_lift": lift,
        "train_joint_count": round(
            support * len(X_train)
        ),
        "train_antecedent_count": round(
            antecedent_support * len(X_train)
        )
    })

print(f"Qualifying discovery rules: {len(rules):,}")

# --------------------------------------------------
# 7. EVALUATE ON UNSEEN 2025 DATA
# --------------------------------------------------

print("\nEVALUATING RULES ON 2025 HOLDOUT DATA")

test_target = X_test[TARGET].to_numpy(dtype=bool)

for rule in rules:

    mask = X_test[
        rule["antecedent_items"]
    ].all(axis=1).to_numpy(dtype=bool)

    antecedent_count = int(mask.sum())
    joint_count = int((mask & test_target).sum())

    confidence = (
        joint_count / antecedent_count
        if antecedent_count
        else np.nan
    )

    lift = (
        confidence / test_baseline
        if test_baseline > 0
        else np.nan
    )

    rule["test_antecedent_count"] = antecedent_count
    rule["test_joint_count"] = joint_count
    rule["test_support"] = joint_count / len(X_test)
    rule["test_confidence"] = confidence
    rule["test_lift"] = lift

    rule["holdout_consistent"] = bool(
        antecedent_count >= MIN_HOLDOUT_COUNT
        and confidence >= MIN_CONFIDENCE
        and lift >= MIN_LIFT
    )

rule_columns = [
    "antecedent",
    "consequent",
    "train_support",
    "train_confidence",
    "train_lift",
    "train_joint_count",
    "train_antecedent_count",
    "test_antecedent_count",
    "test_joint_count",
    "test_support",
    "test_confidence",
    "test_lift",
    "holdout_consistent"
]

rules_df = pd.DataFrame(
    rules,
    columns=rule_columns
)

rules_df = rules_df.sort_values(
    ["train_lift", "train_support"],
    ascending=False
)

rules_df.to_csv(
    REPORTS / "all_severe_collision_rules.csv",
    index=False
)

consistent = rules_df[
    rules_df["holdout_consistent"].eq(True)
]

consistent.to_csv(
    REPORTS / "holdout_consistent_rules.csv",
    index=False
)

print(f"\nTotal discovered rules: {len(rules_df):,}")
print(f"Holdout-consistent rules: {len(consistent):,}")

if not rules_df.empty:

    print("\nTOP 15 RULES BY DISCOVERY LIFT")

    print(
        rules_df[[
            "antecedent",
            "train_support",
            "train_confidence",
            "train_lift",
            "test_confidence",
            "test_lift",
            "holdout_consistent"
        ]].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

# --------------------------------------------------
# 8. ALGORITHM COMPARISON CHART
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

axes[0].bar(
    comparison["algorithm"],
    comparison["execution_seconds"],
    color=["#2563EB", "#0D9488"]
)

axes[0].set_title("Mining Execution Time")
axes[0].set_ylabel("Seconds")

axes[1].bar(
    comparison["algorithm"],
    comparison["frequent_itemsets"],
    color=["#2563EB", "#0D9488"]
)

axes[1].set_title("Frequent Itemsets Discovered")
axes[1].set_ylabel("Number of itemsets")

plt.tight_layout()

plt.savefig(
    FIGURES / "algorithm_comparison.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. TOP RULES - DISCOVERY VS HOLDOUT
# --------------------------------------------------

if not rules_df.empty:

    top = rules_df.head(10).iloc[::-1]

    positions = np.arange(len(top))
    width = 0.35

    fig, ax = plt.subplots(figsize=(15, 9))

    ax.barh(
        positions - width / 2,
        top["train_lift"],
        height=width,
        label="2021-2024 discovery",
        color="#2563EB"
    )

    ax.barh(
        positions + width / 2,
        top["test_lift"],
        height=width,
        label="2025 holdout",
        color="#0D9488"
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(top["antecedent"])

    ax.axvline(
        1,
        color="gray",
        linestyle="--",
        label="No association"
    )

    ax.set_xlabel("Lift")
    ax.set_title(
        "Severe Collision Rules: Temporal Consistency"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / "rule_lift_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 10. SAVE EXPERIMENT SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([{
    "discovery_records": len(X_train),
    "holdout_records": len(X_test),
    "minimum_support": MIN_SUPPORT,
    "minimum_confidence": MIN_CONFIDENCE,
    "minimum_lift": MIN_LIFT,
    "maximum_itemset_length": MAX_LENGTH,
    "discovery_severe_baseline": train_baseline,
    "holdout_severe_baseline": test_baseline,
    "apriori_seconds": apriori_time,
    "fpgrowth_seconds": fp_time,
    "same_itemsets": same_itemsets,
    "same_support_values": same_support,
    "discovered_rules": len(rules_df),
    "holdout_consistent_rules": len(consistent)
}])

summary.to_csv(
    REPORTS / "experiment_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("ASSOCIATION MINING COMPLETED")
print("=" * 70)

print(comparison.to_string(index=False))

print(f"\nReports: {REPORTS}")
print(f"Charts: {FIGURES}")
