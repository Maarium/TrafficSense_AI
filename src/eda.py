import gc
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/processed"
FIGURES = ROOT / "results/figures/eda"
REPORTS = ROOT / "reports/eda"

FIGURES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 12
})

print("=" * 70)
print("TRAFFICSENSE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 70)


# --------------------------------------------------
# REUSABLE VISUALIZATION FUNCTIONS
# --------------------------------------------------

def save_chart(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}.png",
        bbox_inches="tight"
    )

    plt.close()

    print(f"[SAVED] {name}.png")


def bar_chart(series, title, name,
              xlabel="Category", horizontal=False):

    series = series.dropna()

    plt.figure(figsize=(12, 7))

    if horizontal:

        series.sort_values().plot(
            kind="barh",
            color="#287D8E"
        )

        plt.xlabel("Number of records")
        plt.ylabel(xlabel)

    else:

        series.plot(
            kind="bar",
            color="#287D8E"
        )

        plt.xlabel(xlabel)
        plt.ylabel("Number of records")
        plt.xticks(rotation=35, ha="right")

    plt.title(title)

    save_chart(name)

    series.rename("count").to_csv(
        REPORTS / f"{name}.csv"
    )


def category_counts(df, column):

    return (
        df[column]
        .astype("string")
        .fillna("Unmapped or missing")
        .value_counts()
    )


# --------------------------------------------------
# SECTION A: COLLISION ANALYSIS
# --------------------------------------------------

print("\nLOADING COLLISION DATA")

c = pd.read_parquet(
    DATA / "collisions_cleaned.parquet"
)

print(f"Collision records: {len(c):,}")


# 01. Yearly collision distribution

yearly = (
    c.groupby("collision_year")
    .size()
    .sort_index()
)

bar_chart(
    yearly,
    "Reported Road Collisions by Year",
    "01_yearly_collisions",
    "Year"
)


# 02. Monthly collision trends

monthly = (
    c.set_index("event_date")
    .resample("MS")
    .size()
)

plt.figure(figsize=(15, 6))

plt.plot(
    monthly.index,
    monthly.values,
    linewidth=2,
    color="#2563EB"
)

plt.title("Monthly Road Collision Trends")
plt.xlabel("Month")
plt.ylabel("Reported collisions")

save_chart("02_monthly_trends")

monthly.rename("collisions").to_csv(
    REPORTS / "02_monthly_trends.csv"
)


# 03. Hourly distribution

hourly = (
    c["event_hour"]
    .value_counts()
    .reindex(range(24), fill_value=0)
    .sort_index()
)

bar_chart(
    hourly,
    "Collision Distribution by Hour",
    "03_hourly_collisions",
    "Hour of day"
)


# 04. Day of week distribution

days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

daily = (
    c["day_name"]
    .value_counts()
    .reindex(days, fill_value=0)
)

bar_chart(
    daily,
    "Collision Distribution by Day of Week",
    "04_daily_collisions",
    "Day"
)


# 05. Day-hour heatmap

heatmap = pd.crosstab(
    c["day_name"],
    c["event_hour"]
).reindex(
    index=days,
    columns=range(24),
    fill_value=0
)

plt.figure(figsize=(16, 6))

sns.heatmap(
    heatmap,
    cmap="YlOrRd",
    linewidths=0.2
)

plt.title("Collision Frequency by Day and Hour")
plt.xlabel("Hour of day")
plt.ylabel("Day of week")

save_chart("05_day_hour_heatmap")

heatmap.to_csv(
    REPORTS / "05_day_hour_heatmap.csv"
)


# 06. Severity distribution

severity = category_counts(
    c, "collision_severity_label"
)

bar_chart(
    severity,
    "Road Collision Severity Distribution",
    "06_collision_severity",
    "Severity"
)


# 07. Severity trends by year

severity_year = pd.crosstab(
    c["collision_year"],
    c["collision_severity_label"]
)

severity_year.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 7),
    colormap="Set2"
)

plt.title("Collision Severity by Year")
plt.xlabel("Year")
plt.ylabel("Reported collisions")
plt.xticks(rotation=0)

save_chart("07_severity_by_year")

severity_year.to_csv(
    REPORTS / "07_severity_by_year.csv"
)


# 08-13. Environmental and road conditions

attributes = [
    (
        "weather_conditions_label",
        "Collisions by Weather Condition",
        "08_weather_conditions"
    ),
    (
        "road_surface_conditions_label",
        "Collisions by Road Surface Condition",
        "09_road_surface"
    ),
    (
        "light_conditions_label",
        "Collisions by Lighting Condition",
        "10_light_conditions"
    ),
    (
        "road_type_label",
        "Collisions by Road Type",
        "11_road_type"
    ),
    (
        "urban_or_rural_area_label",
        "Urban and Rural Collision Distribution",
        "12_urban_rural"
    ),
    (
        "season",
        "Seasonal Collision Distribution",
        "13_seasonal_collisions"
    )
]

for column, title, name in attributes:

    bar_chart(
        category_counts(c, column),
        title,
        name,
        horizontal=True
    )


# 14. Speed limit distribution

speed = (
    c["speed_limit_clean"]
    .value_counts()
    .sort_index()
)

bar_chart(
    speed,
    "Collisions by Posted Speed Limit",
    "14_speed_limit",
    "Speed limit (mph)"
)


# 15-18. Severity proportions by condition

severity_codes = (
    c[["collision_severity",
       "collision_severity_label"]]
    .drop_duplicates()
    .sort_values("collision_severity")
)

print("\nSeverity code verification:")
print(severity_codes.to_string(index=False))

conditions = [
    ("weather_conditions_label",
     "15_severity_weather"),
    ("light_conditions_label",
     "16_severity_lighting"),
    ("road_surface_conditions_label",
     "17_severity_surface"),
    ("speed_limit_clean",
     "18_severity_speed")
]

for column, name in conditions:

    counts = pd.crosstab(
        c[column],
        c["collision_severity_label"]
    )

    proportions = (
        counts.div(counts.sum(axis=1), axis=0) * 100
    )

    proportions.plot(
        kind="barh",
        stacked=True,
        figsize=(13, 8),
        colormap="Set2"
    )

    plt.title(
        "Severity Proportions by "
        + column.replace("_label", "")
        .replace("_clean", "")
        .replace("_", " ").title()
    )

    plt.xlabel(
        "Percentage of reported collisions"
    )

    plt.ylabel("Condition")
    plt.legend(title="Severity")

    save_chart(name)

    counts.to_csv(
        REPORTS / f"{name}_counts.csv"
    )

    proportions.to_csv(
        REPORTS / f"{name}_percentages.csv"
    )


# 19. Number of vehicles and casualties

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

for ax, column, title in [
    (
        axes[0],
        "number_of_vehicles",
        "Vehicles per Collision"
    ),
    (
        axes[1],
        "number_of_casualties",
        "Casualties per Collision"
    )
]:

    c[column].value_counts().sort_index().plot(
        kind="bar",
        ax=ax,
        color="#287D8E",
        logy=True
    )

    ax.set_title(title)
    ax.set_ylabel("Collision count (log scale)")

save_chart("19_collision_characteristics")


# 20. Geographical collision density

geo = c.loc[
    c["geo_valid"].fillna(False),
    [
        "location_easting_osgr",
        "location_northing_osgr"
    ]
].dropna()

plt.figure(figsize=(11, 13))

plt.hexbin(
    geo["location_easting_osgr"],
    geo["location_northing_osgr"],
    gridsize=160,
    bins="log",
    mincnt=1,
    cmap="inferno"
)

plt.colorbar(label="Collision count (log scale)")
plt.xlabel("British National Grid Easting (m)")
plt.ylabel("British National Grid Northing (m)")
plt.title("Spatial Concentration of Road Collisions")
plt.gca().set_aspect("equal")

save_chart("20_geographical_density")


# 21. Geographic density by year

fig, axes = plt.subplots(
    1, 5, figsize=(22, 8),
    sharex=True, sharey=True
)

extent = (
    geo["location_easting_osgr"].min(),
    geo["location_easting_osgr"].max(),
    geo["location_northing_osgr"].min(),
    geo["location_northing_osgr"].max()
)

for ax, year in zip(axes, range(2021, 2026)):

    subset = c.loc[
        (c["collision_year"] == year)
        & c["geo_valid"].fillna(False),
        [
            "location_easting_osgr",
            "location_northing_osgr"
        ]
    ].dropna()

    ax.hexbin(
        subset["location_easting_osgr"],
        subset["location_northing_osgr"],
        gridsize=70,
        extent=extent,
        mincnt=1,
        bins="log",
        vmin=1,
        vmax=1000,
        cmap="inferno"
    )

    ax.set_title(str(year))
    ax.set_aspect("equal")

fig.suptitle(
    "Geographical Collision Distribution: 2021–2025",
    fontsize=18
)

save_chart("21_geographical_year_comparison")


# 22. Numerical correlation

numeric = [
    "speed_limit_clean",
    "number_of_vehicles",
    "number_of_casualties",
    "event_hour"
]

corr = c[numeric].corr(method="spearman")

plt.figure(figsize=(10, 8))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Spearman Numerical Correlation")

save_chart("22_numerical_correlation")

corr.to_csv(
    REPORTS / "22_numerical_correlation.csv"
)


# Collision analytical summary

print("\nCOLLISION SUMMARY")
print(f"Total collisions: {len(c):,}")
print(f"Highest-count year: {yearly.idxmax()}")
print(f"Highest-count hour: {hourly.idxmax()}:00")
print(f"Highest-count day: {daily.idxmax()}")
print(f"Usable projected coordinates: {len(geo):,}")
print("\nSeverity distribution:")
print(severity.to_string())

del c, geo, subset
gc.collect()


# --------------------------------------------------
# SECTION B: VEHICLE ANALYSIS
# --------------------------------------------------

print("\nLOADING VEHICLE DATA")

v = pd.read_parquet(
    DATA / "vehicles_cleaned.parquet"
)

print(f"Vehicle records: {len(v):,}")


# 23. Vehicle types

bar_chart(
    category_counts(v, "vehicle_type_label"),
    "Vehicles Involved in Reported Collisions",
    "23_vehicle_types",
    horizontal=True
)


# 24. Driver age distribution

plt.figure(figsize=(12, 6))

sns.histplot(
    v["age_of_driver_clean"].dropna(),
    bins=30,
    color="#287D8E"
)

plt.title("Driver Age Distribution")
plt.xlabel("Driver age")
plt.ylabel("Number of involved drivers")

save_chart("24_driver_age")


# 25. Driver age groups

bar_chart(
    category_counts(v, "age_band_of_driver_label"),
    "Collision-Involved Drivers by Age Group",
    "25_driver_age_groups",
    horizontal=True
)


# 26. Vehicle age distribution

plt.figure(figsize=(12, 6))

sns.histplot(
    v["age_of_vehicle_clean"].dropna(),
    bins=35,
    color="#287D8E"
)

plt.title("Age Distribution of Involved Vehicles")
plt.xlabel("Vehicle age (years)")
plt.ylabel("Number of vehicles")

save_chart("26_vehicle_age")


# 27. Driver journey purpose

bar_chart(
    category_counts(
        v, "journey_purpose_of_driver_label"
    ),
    "Driver Journey Purpose",
    "27_journey_purpose",
    horizontal=True
)

del v
gc.collect()


# --------------------------------------------------
# SECTION C: CASUALTY ANALYSIS
# --------------------------------------------------

print("\nLOADING CASUALTY DATA")

a = pd.read_parquet(
    DATA / "casualties_cleaned.parquet"
)

print(f"Casualty records: {len(a):,}")


# 28. Casualty severity

bar_chart(
    category_counts(a, "casualty_severity_label"),
    "Casualty Severity Distribution",
    "28_casualty_severity"
)


# 29. Casualty age distribution

plt.figure(figsize=(12, 6))

sns.histplot(
    a["age_of_casualty_clean"].dropna(),
    bins=30,
    color="#287D8E"
)

plt.title("Casualty Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of casualties")

save_chart("29_casualty_age")


# 30. Casualty class

bar_chart(
    category_counts(a, "casualty_class_label"),
    "Casualties by Road User Class",
    "30_casualty_class",
    horizontal=True
)


# 31. Injury severity by age group

injury = pd.crosstab(
    a["age_band_of_casualty_label"],
    a["casualty_severity_label"]
)

injury.plot(
    kind="barh",
    stacked=True,
    figsize=(13, 8),
    colormap="Set2"
)

plt.title("Casualty Severity by Age Group")
plt.xlabel("Number of casualties")
plt.ylabel("Age group")

save_chart("31_injury_by_age")

injury.to_csv(
    REPORTS / "31_injury_by_age.csv"
)


# 32. Casualty road user types

bar_chart(
    category_counts(a, "casualty_type_label"),
    "Casualties by Road User Type",
    "32_casualty_type",
    horizontal=True
)

del a
gc.collect()


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

figures = list(FIGURES.glob("*.png"))
tables = list(REPORTS.glob("*.csv"))

print("\n" + "=" * 70)
print("EDA COMPLETED")
print("=" * 70)

print(f"Generated charts: {len(figures)}")
print(f"Generated analytical CSV files: {len(tables)}")

print(f"\nCharts directory: {FIGURES}")
print(f"Reports directory: {REPORTS}")
