# TrafficSense AI

**A Hybrid Data Mining Framework for Spatio-Temporal Road Accident Pattern Discovery, Emerging Hotspot Detection and Severity Prediction**

Python · React · FastAPI · Scikit-learn · MLxtend · STATS19

## Overview

TrafficSense AI investigates how recorded road collision conditions, geographical concentrations and temporal changes can be examined within a single data mining framework. It combines association rule mining, density-based clustering, temporal grid analysis, anomaly detection and supervised classification, with an interactive web interface for exploring the results.

The study addresses three complementary questions: which collision conditions recur together, where reported collisions concentrate or increase over time, and how well recorded road and environmental attributes distinguish slight collisions from serious or fatal outcomes.

## Data and study scope

The study uses UK Department for Transport STATS19 road safety data for Great Britain, covering 2021–2025. The three related source tables were profiled, validated and preprocessed; the principal mining experiments operate at collision level.

| Source table | Records | Original attributes |
| --- | ---: | ---: |
| Collisions | 513,801 | 44 |
| Vehicles | 937,265 | 32 |
| Casualties | 652,821 | 24 |
| **Total source rows** | **2,103,887** | — |

Of the collision records, 124,366 (24.21%) have serious or fatal outcomes. A total of 513,748 records have usable spatial coordinates. The target is binary: slight (0) versus serious or fatal (1).

**Data source:** [Department for Transport — Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). Source counts describe the files used in this experiment; subsequent revisions may produce different counts.

## Methodology

The workflow begins with relationship and consistency checks, dictionary-based category decoding, numerical and geographical validation, and temporal feature extraction. Processed tables are stored in Parquet format. The nine association, anomaly and severity-model inputs describe weather, road surface, lighting, road type, urban/rural area, speed limit, time period, day and season.

| Component | Method | Experimental design |
| --- | --- | --- |
| Frequent pattern discovery | Apriori and FP-Growth | 2021–2024 discovery; 2025 rule evaluation. Minimum support 0.005, confidence 0.30, lift 1.20; itemsets up to length 3. |
| Spatial clustering | DBSCAN | Projected coordinates in metres (EPSG:27700); epsilon 150 m, minimum samples 10. Descriptive analysis across 2021–2025. |
| Hotspot evolution | Fixed-grid temporal analysis | 1 km × 1 km cells; 2021–2023 baseline, 2024 alert discovery, 2025 persistence evaluation. |
| Anomaly detection | Isolation Forest | 150 trees; up to 100,000 training records from 2021–2023; threshold calibrated at the 2024 score distribution's 98th percentile. |
| Severity classification | Decision Tree and Random Forest | Training in 2021–2023, validation in 2024, testing in 2025; majority-class Dummy Classifier as baseline. |

Emerging cells require at least 10 annual collisions, an excess of at least five above the historical annual average, and growth of at least 50% for cells with a baseline of at least three. Newly elevated low-baseline cells are identified separately. The temporal analysis uses fixed spatial cells rather than independent yearly DBSCAN labels.

For severity classification, outcome-derived attributes and full-period cluster labels are excluded from the feature set. Classification thresholds are selected on 2024 balanced accuracy, and the final classifier is selected on 2024 average precision. The 2025 data is reserved from model fitting and threshold selection, but was examined in exploratory analysis.

### System architecture

```mermaid
flowchart LR
    A[STATS19 source tables] --> B[Validation and preprocessing]
    B --> C[Feature engineering and EDA]
    C --> D[Association mining]
    B --> E[Spatial and temporal mining]
    C --> F[Anomaly detection and classification]
    C --> G[Research reports and figures]
    D --> G
    E --> G
    F --> G
    F --> H[Trained models]
    G --> I[FastAPI]
    H --> I
    I --> J[React dashboard]
```

## Experimental findings

### Pattern discovery and geographical analysis

| Measure | Observed result |
| --- | ---: |
| Frequent itemsets (each algorithm) | 3,321 |
| Rules satisfying discovery and 2025 evaluation criteria | 43 of 43 |
| DBSCAN clusters | 5,422 |
| Collisions assigned to clusters | 195,866 (38.12%) |
| Observed geographical grid cells, 2021–2025 | 65,776 |
| Emerging or newly elevated cells, 2025 | 259 |
| Persistent high-count cells, 2025 | 1,202 |
| Declining cells, 2025 | 293 |
| Isolation Forest flags, 2025 | 1,588 of 101,525 (1.56%) |

Apriori and FP-Growth returned identical itemsets and support values. Their observed runtimes were 3.621 s and 5.502 s, respectively, for the selected configuration; this single-run comparison does not establish general algorithmic superiority.

The strongest discovery rule, Sunday combined with a posted speed limit of 60 mph, had a confidence of 43.49% and lift of 1.6572 in 2025. These describe severity among reported collisions matching the rule, not accident occurrence risk.

Of 267 cells flagged in 2024, 40 met the same alert criteria in 2025 (14.98%), compared with 219 of 60,264 other historically observed cells (0.36%). The comparison is descriptive and is not matched on historical collision volume. Isolation Forest also flagged records with unavailable input values, so unusual environmental profiles and data-completeness patterns warrant separate interpretation.

### Severity classification

Results on the 2025 temporal test set (101,525 records; 26.24% severe):

| Metric | Dummy classifier | Decision Tree | Random Forest |
| --- | ---: | ---: | ---: |
| Accuracy | 0.7376 | 0.6168 | 0.6007 |
| Balanced accuracy | 0.5000 | 0.5583 | 0.5611 |
| Precision (severe) | 0.0000 | 0.3271 | 0.3235 |
| Recall (severe) | 0.0000 | 0.4352 | 0.4776 |
| F1 (severe) | 0.0000 | 0.3735 | 0.3857 |
| ROC-AUC | 0.5000 | 0.5829 | 0.5883 |
| Average precision | 0.2624 | 0.3243 | 0.3357 |

Random Forest was selected using validation average precision. It identified 12,726 of the 26,644 serious or fatal collisions in 2025. Road type, speed limit and urban/rural area were the leading impurity-based feature importances. Although it improves severe-class detection over the majority baseline, the model's discrimination is weak and does not support operational deployment.

Selected experiment summaries: [association mining](reports/association/experiment_summary.csv), [spatial clustering](reports/spatial/dbscan_summary.csv), [temporal validation](reports/spatial/temporal_validation.csv), [anomaly detection](reports/anomaly/anomaly_summary.csv) and [classifier comparison](reports/classification/model_comparison.csv).

## Application

The React interface presents nine modules: overview, exploratory analysis, association mining, spatial clustering, hotspot evolution, anomaly detection, model evaluation, severity prediction and project information. FastAPI serves analytical reports and evaluates collision profiles using the serialized Python models. The application includes 32 EDA charts, filterable tables, geographical visualizations and interactive severity and anomaly scores.

**Technology:** React, Vite and CSS; Python, FastAPI and Uvicorn; Pandas, NumPy, Scikit-learn and MLxtend; Matplotlib, Seaborn, Plotly, Folium and PyProj; CSV, Parquet and Joblib.

## Reproducing the project

The original development environment was Linux, Python 3.14.4 and Node.js 24.24.0. Commands below assume Bash and are run from the repository root unless noted.

### 1. Install dependencies

```bash
git clone https://github.com/Maarium/TrafficSense_AI.git
cd TrafficSense_AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
(cd frontend && npm ci)
```

Use the documented Python version for the frozen dependencies. The repository excludes the virtual environment, npm dependencies, raw and processed data, and generated model binaries.

### 2. Obtain source data

Download the relevant STATS19 collision, vehicle and casualty files and accompanying data guide from the [official source](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). Ensure that each CSV contains the 2021–2025 records in the schema used by the project (combine annual files if necessary, retaining their headers once). Arrange the inputs as follows:

```text
datasets/
├── collisions.csv
├── vehicles.csv
├── casualties.csv
└── data_dictionary.xlsx
```

The preprocessing script expects the dictionary workbook's `2024_code_list` and `2011_to_2024_conversion` sheets. Exact historical source versions are not pinned in the repository; verify row counts and field definitions before reproducing the experiments.

### 3. Generate data, reports and models

```bash
(
set -e
mkdir -p reports results models datasets/processed
python src/data_profiling.py
python src/inspect_dictionary.py
python src/validate_relationships.py
python src/preprocess.py
python src/eda.py
python src/feature_engineering.py
python src/association_mining.py
python src/spatial_clustering.py
python src/temporal_hotspots.py
python src/hotspot_map.py
python src/anomaly_detection.py
python src/severity_classification.py
)
```

The pipeline creates the reports, processed datasets, figures, map and model artifacts required for the dashboard. A fresh clone is not a self-contained live demo until those artifacts have been generated. Only load Joblib artifacts from trusted sources.

### 4. Launch the dashboard

Backend (first terminal, from repository root):

```bash
source .venv/bin/activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Frontend (second terminal, from repository root):

```bash
cd frontend
npm run dev
```

| Service | Local address |
| --- | --- |
| React dashboard | http://localhost:5173/ |
| Backend health | http://127.0.0.1:8000/api/health |
| API documentation | http://127.0.0.1:8000/docs |
| Folium map | http://127.0.0.1:8000/map |

Check the backend health endpoint for missing artifacts before opening the dashboard. External street map tiles require internet access; projected-coordinate visualizations do not require a map tile API.

## Repository structure

```text
TrafficSense_AI/
├── backend/            # FastAPI endpoints
├── frontend/           # React application and Vite configuration
├── src/                # Preprocessing, mining and evaluation scripts
├── reports/            # Selected experimental summaries
├── datasets/           # Local inputs and processed data (not tracked)
├── models/             # Locally generated trained models (not tracked)
├── results/            # Locally generated charts and maps (not tracked)
├── requirements.txt    # Python dependencies
└── README.md
```

## Interpretation and limitations

STATS19 describes reported personal-injury collisions. Without traffic exposure, collision counts cannot establish location-specific accident probabilities. Association rules and impurity-based feature importance are not causal explanations. DBSCAN may join adjacent dense regions into large connected clusters, and hotspot classifications depend on grid size and heuristic thresholds. Anomaly flags are model-generated, not independently verified labels. Severity scores are not calibrated probabilities and are conditional on a reported collision profile.

Further work should examine sensitivity to spatial and temporal parameters, compare alerts against baseline-matched locations, incorporate richer pre-outcome features and exposure measures, and validate findings on independent periods and local datasets before considering operational use.

## References

- UK Department for Transport. [Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
- Agrawal, R., & Srikant, R. (1994). *Fast Algorithms for Mining Association Rules*. VLDB.
- Han, J., Pei, J., & Yin, Y. (2000). *Mining Frequent Patterns without Candidate Generation*. ACM SIGMOD.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise*. KDD.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE ICDM.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32.

---

Academic data mining project · [Maarium](https://github.com/Maarium)
