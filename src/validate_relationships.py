import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets"

dtype = {"collision_index": "string"}

c = pd.read_csv(
    DATA / "collisions.csv",
    usecols=[
        "collision_index",
        "number_of_vehicles",
        "number_of_casualties"
    ],
    dtype=dtype
)

v = pd.read_csv(
    DATA / "vehicles.csv",
    usecols=["collision_index", "vehicle_reference"],
    dtype=dtype
)

a = pd.read_csv(
    DATA / "casualties.csv",
    usecols=[
        "collision_index",
        "vehicle_reference",
        "casualty_reference"
    ],
    dtype=dtype
)

print("=" * 70)
print("DATASET RELATIONSHIP VALIDATION")
print("=" * 70)

checks = {
    "Missing collision IDs": c.collision_index.isna().sum(),

    "Duplicate collision IDs":
        c.duplicated(["collision_index"]).sum(),

    "Duplicate vehicle keys":
        v.duplicated([
            "collision_index",
            "vehicle_reference"
        ]).sum(),

    "Duplicate casualty keys":
        a.duplicated([
            "collision_index",
            "casualty_reference"
        ]).sum(),

    "Vehicles without matching collision":
        (~v.collision_index.isin(c.collision_index)).sum(),

    "Casualties without matching collision":
        (~a.collision_index.isin(c.collision_index)).sum()
}

vehicle_keys = pd.MultiIndex.from_frame(
    v[["collision_index", "vehicle_reference"]]
)

casualty_keys = pd.MultiIndex.from_frame(
    a[["collision_index", "vehicle_reference"]]
)

checks["Casualties without matching vehicle"] = (
    ~casualty_keys.isin(vehicle_keys)
).sum()

vehicle_counts = v.groupby("collision_index").size()
casualty_counts = a.groupby("collision_index").size()

checks["Collision vehicle count mismatches"] = (
    c["collision_index"].map(vehicle_counts).fillna(0)
    != c["number_of_vehicles"]
).sum()

checks["Collision casualty count mismatches"] = (
    c["collision_index"].map(casualty_counts).fillna(0)
    != c["number_of_casualties"]
).sum()

for name, value in checks.items():
    status = "PASS" if value == 0 else "REVIEW"
    print(f"[{status}] {name}: {value:,}")

pd.DataFrame(
    checks.items(),
    columns=["validation_check", "issue_count"]
).to_csv(
    ROOT / "reports/relationship_validation.csv",
    index=False
)

print("\nRELATIONSHIP VALIDATION COMPLETED")
