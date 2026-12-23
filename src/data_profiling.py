import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

datasets = {
    "collisions": "collisions.csv",
    "vehicles": "vehicles.csv",
    "casualties": "casualties.csv"
}

summary = []
yearly = {}

print("=" * 70)
print("TRAFFICSENSE AI - DATA PROFILING")
print("=" * 70)

for name, filename in datasets.items():

    print(f"\n{'=' * 70}")
    print(f"DATASET: {name.upper()}")
    print("=" * 70)

    df = pd.read_csv(
        DATA / filename,
        dtype={
            "collision_index": "string",
            "collision_ref_no": "string"
        },
        low_memory=False
    )

    rows, columns = df.shape
    duplicates = int(df.duplicated().sum())
    missing = int(df.isna().sum().sum())

    print(f"Records: {rows:,}")
    print(f"Columns: {columns}")
    print(f"Duplicate rows: {duplicates:,}")
    print(f"Missing cells: {missing:,}")
    print(f"Missing percentage: {missing / df.size * 100:.2f}%")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MiB")

    profile = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (df.isna().mean() * 100).round(2).values,
        "unique_values": df.nunique().values,
        "minus_one_count": df.isin([-1, "-1"]).sum().values
    })

    profile = profile.sort_values(
        "missing_percentage",
        ascending=False
    )

    print("\nCOLUMN QUALITY REPORT:")
    print(profile.to_string(index=False))

    print("\nRECORDS BY YEAR:")
    counts = df["collision_year"].value_counts().sort_index()
    print(counts.to_string())

    yearly[name] = counts

    profile.to_csv(
        REPORTS / f"{name}_profile.csv",
        index=False
    )

    df.head(20).to_csv(
        REPORTS / f"{name}_sample.csv",
        index=False
    )

    df.describe(include="all").transpose().to_csv(
        REPORTS / f"{name}_statistics.csv"
    )

    summary.append({
        "dataset": name,
        "records": rows,
        "columns": columns,
        "duplicate_rows": duplicates,
        "missing_cells": missing,
        "missing_percentage": round(missing / df.size * 100, 2)
    })

    del df

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORTS / "dataset_summary.csv",
    index=False
)

pd.DataFrame(yearly).to_csv(
    REPORTS / "yearly_distribution.csv"
)

print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))
print(f"\nTotal records: {summary_df['records'].sum():,}")

print("\nDATA PROFILING COMPLETED")
print(f"Reports directory: {REPORTS}")
