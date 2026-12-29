# Employee Engagement, Satisfaction, and Burnout Diagnostic Analysis at Palo Alto Networks

![Python](https://img.shields.io/badge/Python-3.11+-2563EB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49+-E11D48?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-4F46E5?style=flat-square&logo=plotly&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Logistic_Regression-0D9488?style=flat-square&logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/Data-1%2C000_Synthetic_Records-D97706?style=flat-square)

> [!IMPORTANT]
> **Synthetic / Demo Data Disclaimer:** This internship portfolio project uses **1,000 artificially generated employee records** (`seed=42`). It does **not** belong to Palo Alto Networks, does **not** represent real employees or internal HR records, and `Burnout_Score` is a **synthetic diagnostic indicator** — **not** a medical or clinical diagnosis.

---

## Project Overview

A clean, compact, end-to-end **HR Data Analytics & Machine Learning** portfolio project designed to be easy to read, run, and explain in a fresher Data Analyst interview.

It covers the full analytics workflow:
1. Generating a reproducible 1,000-record synthetic HR dataset (`CSV`, no database required).
2. Validating and cleaning data (schema check, duplicate removal, missing-value imputation, score-range validation).
3. Exploring engagement, satisfaction, overtime, synthetic burnout indicators, and attrition patterns through an interactive **Streamlit + Plotly** dashboard.
4. Predicting employee attrition risk using a single leakage-free **Logistic Regression** model (`Pipeline` + stratified 80/20 split).
5. Producing dynamic, non-causal **HR insights**, **practical recommendations**, and **2 downloadable reports**.

---

## Quick Run (Terminal / PowerShell)

Terminal (PowerShell) open karke ye commands run karein:

```powershell
cd "Employee-Burnout-Analysis"
python -m streamlit run app.py
```

*(Browser me automatically dashboard open ho jayega, usually `http://localhost:8501` par.)*

Pehli baar naye environment me packages install karne ke liye:

```powershell
pip install -r requirements.txt
```

Tests run karne ke liye:

```powershell
python -m pytest -v
```

---

## Tech Stack (What Is Used & Why)

| Technology | Purpose in This Project |
| --- | --- |
| **Python 3.11+** | Core programming language |
| **Pandas** | CSV loading, data cleaning, filtering, grouping, and summary tables |
| **NumPy** | Reproducible synthetic data generation, numeric logic, and linear trendlines |
| **Plotly** (`express`, `graph_objects`) | Interactive charts (bars, histograms, scatter plot, correlation heatmap, confusion matrix) |
| **Streamlit** | Web dashboard UI, sidebar filters, KPI cards, tabs, prediction form, caching, and downloads |
| **Scikit-learn** | `LogisticRegression`, `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, evaluation metrics |
| **Joblib** | Saving the trained Logistic Regression pipeline (`models/attrition_logistic_regression.joblib`) |
| **Pytest** | Automated unit, data-cleaning, ML no-leakage, and Streamlit `AppTest` smoke testing |

*(No MySQL or external database is used.)*

---

## Project Structure

```text
Employee-Burnout-Analysis/
├── app.py                                # Streamlit dashboard (4 tabs, 4 KPIs, 3 filters)
├── utils.py                              # Cleaning, KPIs, insights, Logistic Regression & exports
├── test_app.py                           # Automated pytest suite (5 tests)
├── requirements.txt                      # Python package dependencies
├── README.md                             # Project documentation
├── data/
│   ├── generate_employee_data.py         # Reproducible 1,000-row synthetic data generator
│   └── employee_data.csv                 # Main synthetic dataset (1,000 rows × 19 columns)
├── models/
│   └── attrition_logistic_regression.joblib  # Saved trained Logistic Regression pipeline
├── reports/
│   ├── cleaned_employee_data.csv         # Exported cleaned dataset
│   └── hr_insights_report.md             # Exported HR Insights & Recommendations report
├── screenshots/                          # Dashboard preview screenshots used in README
└── .streamlit/
    └── config.toml                       # Light theme (blue/cool off-white) & headless config
```

---

## How the Project Works (Workflow)

```text
data/generate_employee_data.py
        │
        ▼
data/employee_data.csv (1,000 rows × 19 columns, seed=42)
        │
        ▼
utils.py ──► load_data() ──► clean_data() (schema check, dedup, impute, range clip)
        │
        ▼
app.py   ──► 3 Cascading Sidebar Filters (Department, Gender, Job Role)
        │
        ├──► 4 Live KPI Cards (Total Employees, Avg Satisfaction, Avg Engagement, Attrition Rate)
        ├──► 4 Dashboard Tabs (Overview | Employee Analysis | ML Prediction | Insights & Reports)
        └──► 2 Working Downloads (Cleaned CSV | HR Insights Report .md)
```

- **Caching:** `@st.cache_data` caches dataset loading/cleaning and `@st.cache_resource` caches the trained Logistic Regression model so interactions stay fast.

---

## Dataset Details (1,000 Synthetic Records, 19 Columns)

| Category | Columns | Notes / Range |
| --- | --- | --- |
| **Identity & Profile** | `Employee_ID`, `Age`, `Gender`, `Department`, `Job_Role` | Unique `EMP-0001`–`EMP-1000`, Ages `22–62`, 8 departments |
| **Job & Workload** | `Salary`, `Years_At_Company`, `Work_Hours`, `Overtime_Hours`, `Absenteeism_Days`, `Training_Hours` | Salary `$68k–$310k`, Work Hrs `32–65`, Overtime `0–25` |
| **Engagement & Survey** | `Job_Satisfaction`, `Work_Life_Balance`, `Manager_Support`, `Career_Growth` | Likert scale `1.00–5.00` |
| **Indices** | `Stress_Level`, `Engagement_Score`, `Burnout_Score` | Stress `1–10`, Engagement `0–100`, Burnout `0–100` *(synthetic)* |
| **Target** | `Attrition` | Binary label: `Yes` / `No` (`17.0%` overall attrition) |

**Data Quality Check (Full Dataset):** `1,000` raw rows → `1,000` cleaned rows · `0` missing values · `0` duplicate `Employee_ID`s · `0` out-of-range values clipped.  
*(The cleaning pipeline in `utils.py` is also tested on dirty inputs containing missing values, duplicate IDs, inconsistent casing, and out-of-range scores.)*

---

## Dashboard Features

**Modern Executive Color Theme:** Deep navy gradient header, soft `#F4F7FB` canvas, crisp white cards, and semantic color accents (Blue `#2563EB`, Teal `#0D9488`, Indigo `#4F46E5`, Amber `#D97706`, Rose `#E11D48`).

- **3 Cascading Sidebar Filters:** `Department`, `Gender`, and `Job Role` (automatically scoped to selected departments) + `Reset Filters` button. Every KPI, chart, insight, recommendation, and download updates live.
- **4 Dynamic KPI Cards:**
  - **Total Employees** (`1,000` unfiltered)
  - **Average Satisfaction** (`3.56 / 5`)
  - **Average Engagement** (`69.3 / 100`)
  - **Attrition Rate** (`17.0%` — `170` departures)
- **4 Clean Tabs:**
  1. **Overview** — Employees by Department, Department-wise Satisfaction (with cohort average line), Attrition Rate by Department (%), and Department Summary table.
  2. **Employee Analysis** — Engagement Score Distribution, Burnout Score Distribution (`65` threshold), Overtime vs Burnout scatter plot (with linear trendline colored by Attrition), and Key Correlation Heatmap *(non-causal)*.
  3. **ML Prediction** — Single **Logistic Regression** model evaluation metrics, Confusion Matrix heatmap, interactive Employee Input Form, Attrition Probability bar, and **Low / Moderate / High** risk category card.
  4. **Insights & Reports** — Dynamic HR insights, prioritized practical HR recommendations (`High` / `Medium` / `Standard`), Data Quality summary, dataset preview table, and **2 working downloads**:
     - `cleaned_employee_data.csv` (filtered cleaned data)
     - `hr_insights_report.md` (filtered executive summary, insights, recommendations, and department table)

---

## Dashboard Screenshots

### 1. Overview Tab — Executive KPIs & Department Charts
Displays the navy gradient header, synthetic data disclaimer banner, **3 cascading sidebar filters** (`Department`, `Gender`, `Job Role`), **4 live KPI cards** (`1,000` employees, `3.56 / 5` satisfaction, `69.3 / 100` engagement, `17.0%` attrition), **Employees by Department** bar chart (blue), and **Department-Wise Satisfaction** chart (teal, with cohort average dashed line).

![Overview Dashboard — KPIs and Department Charts](./screenshots/01_overview_dashboard.png)

### 2. Overview Tab (Scrolled) — Attrition by Department & Summary Table
Shows **Attrition Rate by Department (%)** (rose gradient with overall average dashed line, highest in Customer Support at `21.6%` and lowest in People & HR at `7.1%`) along with the complete **Department Summary** table.

![Overview Tab — Attrition Rate and Department Summary Table](./screenshots/02_overview_attrition_table.png)

### 3. Employee Analysis Tab — Engagement, Burnout, Overtime & Correlations
Features **Engagement Score Distribution** histogram (indigo), **Burnout Score Distribution** (`65+` high tier highlighted in rose), **Overtime Hours vs Burnout Score** scatter plot with linear trendline colored by Attrition, and the **Key Correlations Heatmap** (blue → white → rose, non-causal associations).

![Employee Analysis Tab — Engagement, Burnout, Overtime and Correlation Heatmap](./screenshots/03_employee_analysis.png)

### 4. ML Prediction Tab — Logistic Regression Evaluation & Attrition Predictor
Shows the **Logistic Regression** held-out test metrics (`0.730` accuracy, `0.353` precision, `0.706` recall, `0.471` F1, `0.804` ROC-AUC), the **Confusion Matrix** (`[[122, 44], [10, 24]]`), and the interactive **Employee Attrition Predictor** input form (sliders and dropdowns for estimating probability and **Low / Moderate / High** risk category).

![ML Prediction Tab — Confusion Matrix and Attrition Predictor Form](./screenshots/04_ml_prediction.png)

### 5. Insights & Reports Tab — Dynamic Insights, Recommendations & Data Quality
Displays automatically generated **Dynamic HR Insights** (blue accent cards), prioritized **Practical HR Recommendations** (teal accent cards), and the **Data Quality Summary** (`1000 → 1000` rows, `0 → 0` missing, `0` duplicates removed, `0` out-of-range clipped) above the download buttons (`Cleaned CSV` and `HR Insights Report`).

![Insights and Reports Tab — HR Insights, Recommendations and Data Quality](./screenshots/05_insights_reports.png)

---

## Machine Learning Methodology & Actual Results

- **Model:** Single **Logistic Regression** classifier (`max_iter=1000`, `class_weight="balanced"` to improve recall on minority `Attrition = Yes` cases).
- **Split:** Stratified **80/20** train-test split (`800` train / `200` test, `random_state=42`).
- **Leakage Prevention:** `Employee_ID` and `Attrition` are excluded from features; `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` run inside a scikit-learn `Pipeline` fit **only on the training split**.
- **Risk Categories:** `Low` (`< 35%`), `Moderate` (`35%–64.9%`), `High` (`>= 65%`).

**Evaluated Test Set Metrics (200 held-out synthetic records):**

| Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| `0.7300` | `0.3529` | `0.7059` | `0.4706` | `0.8039` |

**Confusion Matrix:** `[[122, 44], [10, 24]]` *(TN = 122, FP = 44, FN = 10, TP = 24)*

---

## Key Diagnostic Snapshot (Unfiltered Synthetic Data)

- **Highest Burnout Score:** Sales & GTM (`54.9 / 100`) vs People & HR (`32.9 / 100`).
- **Highest Weekly Overtime:** Sales & GTM (`7.9 hrs/week`).
- **Lowest Job Satisfaction:** Customer Support (`3.40 / 5.0`).
- **Highest Observed Attrition:** Customer Support (`21.6%`), followed by Security Research (`20.6%`).
- **Observed Associations (Not Causal):** Overtime vs Burnout Score `r = +0.71`; Job Satisfaction vs Engagement Score `r = +0.68`.

---

## Installation & How to Run

### 1. Open the project folder
```powershell
cd "Employee-Burnout-Analysis"
```

### 2. (Optional) Create & activate a virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
*(macOS / Linux: `source .venv/bin/activate`)*

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. (Optional) Regenerate the synthetic dataset
*(Already generated at `data/employee_data.csv` — run only if you want to recreate it.)*
```powershell
python data/generate_employee_data.py
```

### 5. Run automated tests
```powershell
python -m pytest -v
```
*(Latest run: **5 passed in 4.65s** — covers dataset checks, dirty-data cleaning, KPIs/filters/insights, Logistic Regression no-leakage, and Streamlit `AppTest` smoke rendering.)*

### 6. Launch the Streamlit dashboard
```powershell
python -m streamlit run app.py
```
The dashboard will open automatically in your browser (typically at `http://localhost:8501`).

---

## Deployment (GitHub & Streamlit Community Cloud)

1. Push the `Employee-Burnout-Analysis/` folder to a GitHub repository (including `data/employee_data.csv`, `app.py`, `utils.py`, `requirements.txt`, and `.streamlit/config.toml`).
2. On [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**, select your repository and branch, and set **Main file path** to `app.py` (or `Employee-Burnout-Analysis/app.py` if nested).
3. All file paths are relative and no API keys, secrets, or database credentials are required.

---

## Limitations & Ethical Notes

- **Synthetic Data Only:** All findings come from artificially generated records and must never be attributed to Palo Alto Networks.
- **Correlation ≠ Causation:** Statistical correlations show association only, not cause-and-effect.
- **Not a Clinical or HR Decision Tool:** `Burnout_Score` and attrition probabilities are portfolio demonstrations only — real organizations should keep well-being analytics aggregated and anonymous, and never use model predictions for automated HR actions.


Run project
cd "Employee-Burnout-Analysis"
python -m streamlit run app.py