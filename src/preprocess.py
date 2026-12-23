import gc
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets"
OUTPUT = DATA / "processed"
REPORTS = ROOT / "reports/preprocessing"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TRAFFICSENSE AI - DATA PREPROCESSING")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD OFFICIAL DATA DICTIONARY
# --------------------------------------------------

dictionary = pd.read_excel(
    DATA / "data_dictionary.xlsx",
    sheet_name="2024_code_list",
    dtype="string",
    keep_default_na=False
).replace(r"^\s*$", pd.NA, regex=True)

dictionary.columns = (
    dictionary.columns.str.strip().str.lower()
)

def normalize_codes(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"^([+-]?\d+)\.0+$",
            r"\1",
            regex=True
        )
    )

dictionary["table"] = (
    dictionary["table"].str.strip().str.lower().ffill()
)

dictionary["field name"] = (
    dictionary["field name"]
    .str.strip()
    .str.lower()
)

dictionary["field name"] = (
    dictionary.groupby("table")["field name"].ffill()
)

dictionary["code/format"] = normalize_codes(
    dictionary["code/format"]
)

dictionary["label"] = dictionary["label"].str.strip()

dictionary = dictionary.dropna(
    subset=["table", "field name", "code/format", "label"]
)

print(f"\nDictionary entries: {len(dictionary):,}")

# --------------------------------------------------
# 2. BUILD CATEGORY MAPPINGS
# --------------------------------------------------

mappings = {}
conflicts = []

for (table, field), group in dictionary.groupby(
    ["table", "field name"]
):

    mapping = {}

    for code, rows in group.groupby("code/format"):

        labels = rows["label"].dropna().unique()

        if len(labels) == 1:
            mapping[code] = labels[0]
        else:
            conflicts.append({
                "table": table,
                "field": field,
                "code": code,
                "labels": " | ".join(labels)
            })

    mappings[(table, field)] = mapping

print(f"Field mappings available: {len(mappings)}")
print(f"Ambiguous dictionary codes: {len(conflicts)}")

pd.DataFrame(
    conflicts,
    columns=["table", "field", "code", "labels"]
).to_csv(
    REPORTS / "dictionary_conflicts.csv",
    index=False
)

# Preserve official historical conversion instructions

conversion = pd.read_excel(
    DATA / "data_dictionary.xlsx",
    sheet_name="2011_to_2024_conversion"
)

conversion.to_csv(
    REPORTS / "historical_code_conversion.csv",
    index=False
)

# --------------------------------------------------
# 3. SELECT ATTRIBUTES FOR CATEGORY DECODING
# --------------------------------------------------

categorical_fields = {

    "collision": [
        "collision_severity",
        "day_of_week",
        "police_force",
        "first_road_class",
        "road_type",
        "junction_detail",
        "junction_detail_historic",
        "junction_control",
        "light_conditions",
        "weather_conditions",
        "road_surface_conditions",
        "special_conditions_at_site",
        "carriageway_hazards",
        "carriageway_hazards_historic",
        "urban_or_rural_area",
        "pedestrian_crossing",
        "enhanced_severity_collision",
        "trunk_road_flag"
    ],

    "vehicle": [
        "vehicle_type",
        "vehicle_manoeuvre",
        "vehicle_manoeuvre_historic",
        "vehicle_direction_from",
        "vehicle_direction_to",
        "junction_location",
        "skidding_and_overturning",
        "first_point_of_impact",
        "journey_purpose_of_driver",
        "journey_purpose_of_driver_historic",
        "sex_of_driver",
        "age_band_of_driver",
        "propulsion_code",
        "driver_distance_banding",
        "escooter_flag"
    ],

    "casualty": [
        "casualty_class",
        "sex_of_casualty",
        "age_band_of_casualty",
        "casualty_severity",
        "pedestrian_location",
        "pedestrian_movement",
        "casualty_type",
        "enhanced_casualty_severity",
        "casualty_distance_banding",
        "escooter_flag"
    ]
}

# Continuous measurements where negative values
# cannot represent valid physical measurements

numeric_fields = {

    "collision": [
        "speed_limit"
    ],

    "vehicle": [
        "age_of_driver",
        "age_of_vehicle",
        "engine_capacity_cc"
    ],

    "casualty": [
        "age_of_casualty"
    ]
}

datasets = {
    "collision": "collisions",
    "vehicle": "vehicles",
    "casualty": "casualties"
}

summary = []
decoding_report = []
numeric_report = []
historical_report = []
temporal_report = []

# --------------------------------------------------
# 4. PROCESS EACH DATASET SEPARATELY
# --------------------------------------------------

for table, name in datasets.items():

    print("\n" + "=" * 70)
    print(f"PROCESSING: {name.upper()}")
    print("=" * 70)

    df = pd.read_csv(
        DATA / f"{name}.csv",
        dtype={
            "collision_index": "string",
            "collision_ref_no": "string"
        },
        low_memory=False
    )

    original_rows, original_columns = df.shape

    # ----------------------------------------------
    # 5. DECODE CATEGORICAL ATTRIBUTES
    # ----------------------------------------------

    for field in categorical_fields[table]:

        if field not in df.columns:
            continue

        mapping = mappings.get((table, field), {})

        if not mapping:

            print(f"[REVIEW] No mapping: {field}")

            decoding_report.append({
                "dataset": name,
                "field": field,
                "status": "No dictionary mapping",
                "unmapped_count": int(df[field].notna().sum())
            })

            continue

        codes = normalize_codes(df[field])
        labels = codes.map(mapping)

        unmapped = codes.notna() & labels.isna()

        df[f"{field}_label"] = labels.astype("category")

        decoding_report.append({
            "dataset": name,
            "field": field,
            "status": "Decoded",
            "mapped_count": int(labels.notna().sum()),
            "unmapped_count": int(unmapped.sum()),
            "unmapped_codes": ", ".join(
                codes[unmapped].value_counts()
                .head(20).index.astype(str)
            )
        })

        print(
            f"[DECODED] {field}: "
            f"{labels.notna().sum():,} mapped, "
            f"{unmapped.sum():,} unmapped"
        )

    # ----------------------------------------------
    # 6. CLEAN NUMERICAL MEASUREMENTS
    # ----------------------------------------------

    for field in numeric_fields[table]:

        if field not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[field],
            errors="coerce"
        )

        invalid = numeric.lt(0)

        # Preserve original attribute;
        # create a separate cleaned version.

        df[f"{field}_clean"] = numeric.mask(invalid)

        numeric_report.append({
            "dataset": name,
            "field": field,
            "negative_values": int(invalid.sum()),
            "clean_missing": int(
                df[f"{field}_clean"].isna().sum()
            )
        })

        print(
            f"[NUMERIC] {field}: "
            f"{invalid.sum():,} negative values"
        )

    # ----------------------------------------------
    # 7. TEMPORAL FEATURE ENGINEERING
    # ----------------------------------------------

    if table == "collision":

        dates = pd.to_datetime(
            df["date"],
            format="%d/%m/%Y",
            errors="coerce"
        )

        # Handle ISO-formatted dates if present.

        fallback = pd.to_datetime(
            df["date"],
            format="%Y-%m-%d",
            errors="coerce"
        )

        dates = dates.fillna(fallback)

        times = pd.to_datetime(
            df["time"],
            format="%H:%M",
            errors="coerce"
        )

        df["event_date"] = dates
        df["event_month"] = dates.dt.month.astype("Int8")
        df["event_hour"] = times.dt.hour.astype("Int8")
        df["event_quarter"] = dates.dt.quarter.astype("Int8")

        df["is_weekend"] = (
            dates.dt.dayofweek.ge(5)
            .where(dates.notna())
            .astype("Int8")
        )

        df["month_name"] = (
            dates.dt.month_name().astype("category")
        )

        df["day_name"] = (
            dates.dt.day_name().astype("category")
        )

        df["time_period"] = pd.cut(
            df["event_hour"].astype("float64"),
            bins=[-1, 5, 11, 17, 23],
            labels=[
                "Night",
                "Morning",
                "Afternoon",
                "Evening"
            ]
        )

        df["season"] = df["event_month"].map({
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Autumn",
            10: "Autumn",
            11: "Autumn"
        }).astype("category")

        temporal_report.append({
            "invalid_dates": int(dates.isna().sum()),
            "invalid_times": int(times.isna().sum()),
            "year_mismatches": int(
                (
                    dates.notna()
                    & dates.dt.year.ne(df["collision_year"])
                ).sum()
            )
        })

        print(f"Invalid dates: {dates.isna().sum():,}")
        print(f"Invalid times: {times.isna().sum():,}")

        # ------------------------------------------
        # 8. GEOGRAPHICAL VALIDATION
        # ------------------------------------------

        df["geo_valid"] = (
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        )

        print(
            f"Valid geographic coordinates: "
            f"{df['geo_valid'].sum():,}"
        )

        print(
            f"Missing or invalid coordinates: "
            f"{(~df['geo_valid']).sum():,}"
        )

    # ----------------------------------------------
    # 9. AUDIT HISTORICAL ATTRIBUTE COVERAGE
    # ----------------------------------------------

    for field in df.columns:

        if not field.endswith("_historic"):
            continue

        modern_field = field.removesuffix("_historic")

        if modern_field not in df.columns:
            continue

        for year, group in df.groupby("collision_year"):

            historical_report.append({
                "dataset": name,
                "year": year,
                "historic_field": field,
                "modern_field": modern_field,
                "records": len(group),
                "historic_minus_one": int(
                    normalize_codes(group[field]).eq("-1").sum()
                ),
                "modern_minus_one": int(
                    normalize_codes(
                        group[modern_field]
                    ).eq("-1").sum()
                )
            })

    # ----------------------------------------------
    # 10. SAVE OPTIMIZED DATASET
    # ----------------------------------------------

    output_file = OUTPUT / f"{name}_cleaned.parquet"

    df.to_parquet(
        output_file,
        index=False,
        compression="snappy"
    )

    df.head(20).to_csv(
        REPORTS / f"{name}_cleaned_sample.csv",
        index=False
    )

    assert len(df) == original_rows, "Unexpected row loss"

    summary.append({
        "dataset": name,
        "original_records": original_rows,
        "processed_records": len(df),
        "original_columns": original_columns,
        "processed_columns": df.shape[1],
        "records_removed": original_rows - len(df),
        "size_mib": round(
            output_file.stat().st_size / 1024**2,
            2
        )
    })

    print(f"\nSaved: {output_file.name}")
    print(f"Records: {len(df):,}")
    print(f"Columns: {df.shape[1]}")

    del df
    gc.collect()

# --------------------------------------------------
# 11. SAVE PREPROCESSING REPORTS
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORTS / "preprocessing_summary.csv",
    index=False
)

pd.DataFrame(decoding_report).to_csv(
    REPORTS / "category_decoding_report.csv",
    index=False
)

pd.DataFrame(numeric_report).to_csv(
    REPORTS / "numeric_cleaning_report.csv",
    index=False
)

pd.DataFrame(historical_report).to_csv(
    REPORTS / "historical_coverage_report.csv",
    index=False
)

pd.DataFrame(temporal_report).to_csv(
    REPORTS / "temporal_validation.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL PREPROCESSING SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print(
    f"\nTotal processed records: "
    f"{summary_df['processed_records'].sum():,}"
)

print("\nPREPROCESSING COMPLETED")
