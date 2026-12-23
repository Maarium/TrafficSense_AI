import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed"
OUTPUT = DATA / "mining"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TRAFFICSENSE AI - FEATURE ENGINEERING")
print("=" * 70)

columns = [
    "collision_index",
    "collision_year",
    "collision_severity",
    "weather_conditions_label",
    "road_surface_conditions_label",
    "light_conditions_label",
    "road_type_label",
    "urban_or_rural_area_label",
    "speed_limit_clean",
    "time_period",
    "day_name",
    "season"
]

df = pd.read_parquet(
    DATA / "collisions_cleaned.parquet",
    columns=columns
)

print(f"Original records: {len(df):,}")

assert df["collision_index"].is_unique
assert df["collision_severity"].isin([1, 2, 3]).all()

# Binary target: serious or fatal collision

df["severe_collision"] = (
    df["collision_severity"].isin([1, 2])
)

# Convert posted speed limits into categorical items

df["speed_category"] = (
    df["speed_limit_clean"]
    .astype("Int64")
    .astype("string") + " mph"
)

# Rename features for readable association rules

df = df.rename(columns={
    "weather_conditions_label": "Weather",
    "road_surface_conditions_label": "Surface",
    "light_conditions_label": "Lighting",
    "road_type_label": "Road Type",
    "urban_or_rural_area_label": "Area",
    "speed_category": "Speed Limit",
    "time_period": "Time Period",
    "day_name": "Day",
    "season": "Season"
})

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

# Exclude unknown categories from mining items.
# Keep their collision records in the denominator.

unknown_pattern = (
    r"unknown|not known|missing|out of range|"
    r"not recorded|not reported|unallocated|"
    r"undefined|not available|not applicable"
)

for feature in features:

    values = df[feature].astype("string").str.strip()

    unknown = values.str.contains(
        unknown_pattern,
        case=False,
        regex=True,
        na=False
    )

    df[feature] = values.mask(unknown)

    print(
        f"{feature}: "
        f"{df[feature].nunique()} categories, "
        f"{df[feature].isna().sum():,} unavailable"
    )

selected = [
    "collision_index",
    "collision_year",
    *features,
    "severe_collision"
]

df = df[selected]

train = df[df["collision_year"].between(2021, 2024)]
test = df[df["collision_year"].eq(2025)]

assert len(train) + len(test) == len(df)

train.to_parquet(
    OUTPUT / "association_train.parquet",
    index=False
)

test.to_parquet(
    OUTPUT / "association_test.parquet",
    index=False
)

print("\nDATASET SPLIT")
print(f"Discovery records: {len(train):,}")
print(f"Holdout records: {len(test):,}")

print(
    f"Discovery severe proportion: "
    f"{train['severe_collision'].mean():.2%}"
)

print(
    f"Holdout severe proportion: "
    f"{test['severe_collision'].mean():.2%}"
)

print("\nFEATURE ENGINEERING COMPLETED")
