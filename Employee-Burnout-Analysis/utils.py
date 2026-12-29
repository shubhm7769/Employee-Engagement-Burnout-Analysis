"""Simple, modular helper functions for cleaning, KPIs, insights, Logistic Regression & exports.

DISCLAIMER: 100% synthetic/demo data for portfolio use only.
Does NOT represent real Palo Alto Networks employees or medical diagnoses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_TITLE = "Employee Engagement, Satisfaction, and Burnout Diagnostic Analysis at Palo Alto Networks"
SYNTHETIC_DISCLAIMER = (
    "Synthetic / Demo Data Notice: This project uses 1,000 artificially generated employee "
    "records for portfolio demonstration only. It does NOT represent actual Palo Alto Networks employees."
)
CLINICAL_DISCLAIMER = (
    "Burnout Score is a synthetic diagnostic indicator for aggregate HR analysis only — "
    "NOT a medical or clinical diagnosis."
)
HIGH_BURNOUT = 65.0

REQUIRED_COLS = [
    "Employee_ID", "Age", "Gender", "Department", "Job_Role", "Salary", "Years_At_Company",
    "Work_Hours", "Overtime_Hours", "Job_Satisfaction", "Work_Life_Balance", "Engagement_Score",
    "Stress_Level", "Burnout_Score", "Absenteeism_Days", "Training_Hours", "Manager_Support",
    "Career_Growth", "Attrition",
]
NUM_COLS = [
    "Age", "Salary", "Years_At_Company", "Work_Hours", "Overtime_Hours", "Job_Satisfaction",
    "Work_Life_Balance", "Engagement_Score", "Stress_Level", "Burnout_Score", "Absenteeism_Days",
    "Training_Hours", "Manager_Support", "Career_Growth",
]
CAT_COLS = ["Gender", "Department", "Job_Role", "Attrition"]
INT_COLS = ["Age", "Salary", "Absenteeism_Days", "Training_Hours"]
ML_CAT_COLS = ["Gender", "Department", "Job_Role"]

RANGES: Dict[str, Tuple[float, float]] = {
    "Age": (18, 70), "Salary": (30000, 500000), "Years_At_Company": (0, 45), "Work_Hours": (10, 80),
    "Overtime_Hours": (0, 40), "Job_Satisfaction": (1, 5), "Work_Life_Balance": (1, 5),
    "Engagement_Score": (0, 100), "Stress_Level": (1, 10), "Burnout_Score": (0, 100),
    "Absenteeism_Days": (0, 60), "Training_Hours": (0, 200), "Manager_Support": (1, 5), "Career_Growth": (1, 5),
}

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "employee_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the employee CSV dataset with basic file and empty-data checks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at '{p}'. Run python data/generate_employee_data.py.")
    df = pd.read_csv(p)
    if df.empty:
        raise ValueError(f"CSV file '{p}' is empty.")
    return df


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate schema, remove duplicate Employee_IDs, handle missing values, and clip invalid ranges."""
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    raw_rows = len(df)
    clean = df[REQUIRED_COLS].copy()

    # Standardize text fields and Attrition values
    for c in ["Employee_ID", *CAT_COLS]:
        clean[c] = clean[c].astype("string").str.strip()
    clean["Attrition"] = clean["Attrition"].str.lower().map(
        {"yes": "Yes", "y": "Yes", "1": "Yes", "no": "No", "n": "No", "0": "No"}
    )

    missing_before = int(clean.isna().sum().sum())
    dup_ids = int(clean["Employee_ID"].duplicated(keep="first").sum())
    clean = clean.drop_duplicates(subset=["Employee_ID"], keep="first").reset_index(drop=True)

    # Coerce numeric columns and impute missing values (mode for text, median for numeric)
    for c in NUM_COLS:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")

    for c in CAT_COLS:
        clean[c] = clean[c].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        if clean[c].isna().any():
            mode = clean[c].dropna().mode()
            clean[c] = clean[c].fillna(str(mode.iloc[0]) if not mode.empty else "Unknown")
        clean[c] = clean[c].astype(str)
    clean["Employee_ID"] = clean["Employee_ID"].fillna("EMP-UNKNOWN").astype(str)

    for c in NUM_COLS:
        if clean[c].isna().any():
            clean[c] = clean[c].fillna(float(clean[c].median()))

    # Validate & clip out-of-range numeric values
    clipped = 0
    for c, (lo, hi) in RANGES.items():
        n_oor = int(((clean[c] < lo) | (clean[c] > hi)).sum())
        if n_oor:
            clean[c] = clean[c].clip(lo, hi)
            clipped += n_oor

    for c in INT_COLS:
        clean[c] = clean[c].round(0).astype(int)

    quality = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(clean),
        "dup_ids": dup_ids,
        "missing_before": missing_before,
        "missing_after": int(clean.isna().sum().sum()),
        "clipped": clipped,
    }
    return clean, quality


def filter_data(
    df: pd.DataFrame,
    departments: Optional[List[str]] = None,
    genders: Optional[List[str]] = None,
    job_roles: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter the cleaned dataset by Department, Gender, and Job Role."""
    out = df
    if departments is not None:
        out = out[out["Department"].isin(departments)]
    if genders is not None:
        out = out[out["Gender"].isin(genders)]
    if job_roles is not None:
        out = out[out["Job_Role"].isin(job_roles)]
    return out.reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute the 4 main HR KPIs dynamically from the filtered dataset."""
    if df.empty:
        return {"total": 0, "sat": 0.0, "eng": 0.0, "attr_pct": 0.0, "attr_cnt": 0}
    left = df["Attrition"] == "Yes"
    return {
        "total": len(df),
        "sat": round(float(df["Job_Satisfaction"].mean()), 2),
        "eng": round(float(df["Engagement_Score"].mean()), 1),
        "attr_pct": round(float(left.mean() * 100), 1),
        "attr_cnt": int(left.sum()),
    }


def dept_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate core metrics by Department."""
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby("Department", as_index=False)
        .agg(
            Employees=("Employee_ID", "count"),
            Avg_Satisfaction=("Job_Satisfaction", "mean"),
            Avg_Engagement=("Engagement_Score", "mean"),
            Avg_Overtime=("Overtime_Hours", "mean"),
            Avg_Burnout=("Burnout_Score", "mean"),
            Attrition_Rate=("Attrition", lambda s: (s == "Yes").mean() * 100),
        )
        .round(2)
        .sort_values("Avg_Burnout", ascending=False)
        .reset_index(drop=True)
    )


def generate_insights(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Generate dynamic, non-causal HR insights from the filtered dataset."""
    if df.empty:
        return [("No records", "Adjust sidebar filters to view insights.")]
    k, ds = compute_kpis(df), dept_summary(df)
    items = [
        (
            f"Cohort Snapshot ({k['total']:,} synthetic records)",
            f"Average satisfaction is {k['sat']:.2f}/5.0, engagement is {k['eng']:.1f}/100, "
            f"and observed attrition is {k['attr_pct']:.1f}% ({k['attr_cnt']} departures).",
        )
    ]
    if len(ds) >= 2:
        top_b, low_b = ds.iloc[0], ds.iloc[-1]
        low_s = ds.sort_values("Avg_Satisfaction").iloc[0]
        top_o = ds.sort_values("Avg_Overtime", ascending=False).iloc[0]
        top_a = ds.sort_values("Attrition_Rate", ascending=False).iloc[0]
        items.extend([
            (f"Highest burnout score: {top_b['Department']}", f"Avg {top_b['Avg_Burnout']:.1f}/100 vs {low_b['Avg_Burnout']:.1f}/100 in {low_b['Department']}."),
            (f"Lowest satisfaction: {low_s['Department']}", f"Avg {low_s['Avg_Satisfaction']:.2f}/5.0 satisfaction."),
            (f"Highest overtime: {top_o['Department']}", f"Avg {top_o['Avg_Overtime']:.1f} overtime hrs/week."),
            (f"Highest attrition: {top_a['Department']}", f"Observed attrition rate is {top_a['Attrition_Rate']:.1f}%."),
        ])
    if len(df) >= 10:
        r_ob = df["Overtime_Hours"].corr(df["Burnout_Score"])
        r_se = df["Job_Satisfaction"].corr(df["Engagement_Score"])
        if pd.notna(r_ob) and pd.notna(r_se):
            items.append((
                "Observed associations (not causal)",
                f"Overtime vs burnout score r = {r_ob:+.2f}; satisfaction vs engagement r = {r_se:+.2f}. "
                "Correlations reflect co-movement in synthetic data and do not prove causation.",
            ))
    return items


def generate_recommendations(df: pd.DataFrame) -> List[Tuple[str, str, str, str]]:
    """Generate practical HR recommendations tied to filtered department hotspots."""
    if df.empty:
        return []
    ds = dept_summary(df)
    top_ot = ", ".join(ds.sort_values("Avg_Overtime", ascending=False).head(2)["Department"])
    top_att = ", ".join(ds.sort_values("Attrition_Rate", ascending=False).head(2)["Department"])
    low_sat = ", ".join(ds.sort_values("Avg_Satisfaction").head(2)["Department"])
    return [
        ("High", "Workload & Overtime Balance", top_ot, "Audit sustained overtime, set sprint capacity buffers, and rotate on-call schedules."),
        ("High", "Stay Interviews & Retention", top_att, "Conduct confidential stay interviews and pulse checks before voluntary exits."),
        ("Medium", "Manager Support & Check-Ins", top_ot, "Coach managers on supportive 1:1s; keep burnout analytics aggregated at team level."),
        ("Medium", "Career Growth & Learning", low_sat, "Clarify promotion paths, expand mentoring, and protect annual learning time."),
        ("Standard", "Healthy Time-Off Norms", "All Departments", "Encourage PTO usage, reasonable after-hours norms, and voluntary EAP access."),
    ]


def train_logistic_regression(df: pd.DataFrame, random_state: int = 42) -> Dict[str, Any]:
    """Train a single Logistic Regression pipeline on Attrition (stratified 80/20, no leakage)."""
    feature_cols = NUM_COLS + ML_CAT_COLS
    X = df[feature_cols].copy()
    y = (df["Attrition"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ML_CAT_COLS),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "model_name": "Logistic Regression",
        "pipeline": pipeline,
        "features": feature_cols,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "metrics": {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1 Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
        },
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def predict_attrition(pipeline: Pipeline, sample: Dict[str, Any]) -> Tuple[str, float, str]:
    """Predict attrition probability and Low / Moderate / High risk category for one profile."""
    row = pd.DataFrame([{c: sample[c] for c in NUM_COLS + ML_CAT_COLS}])
    prob = float(pipeline.predict_proba(row)[0][1])
    if prob >= 0.65:
        risk = "High"
    elif prob >= 0.35:
        risk = "Moderate"
    else:
        risk = "Low"
    return ("Yes" if prob >= 0.5 else "No"), prob, risk


def build_insights_report_md(
    df: pd.DataFrame,
    insights: List[Tuple[str, str]],
    recs: List[Tuple[str, str, str, str]],
) -> str:
    """Create a clean Markdown HR Insights Report for download."""
    k = compute_kpis(df)
    ds = dept_summary(df)
    lines = [
        "# HR Insights Report",
        "",
        f"> {SYNTHETIC_DISCLAIMER}",
        f"> {CLINICAL_DISCLAIMER}",
        "",
        "## Executive KPI Summary",
        f"- **Total Employees (Filtered):** {k['total']:,}",
        f"- **Average Satisfaction:** {k['sat']:.2f} / 5.0",
        f"- **Average Engagement:** {k['eng']:.1f} / 100",
        f"- **Attrition Rate:** {k['attr_pct']:.1f}% ({k['attr_cnt']} departures)",
        "",
        "## Dynamic HR Insights",
    ]
    for title, detail in insights:
        lines.append(f"- **{title}:** {detail}")
    lines.extend(["", "## Practical HR Recommendations"])
    for priority, area, focus, action in recs:
        lines.append(f"- **[{priority}] {area} ({focus}):** {action}")
    if not ds.empty:
        lines.extend(["", "## Department Summary", "", "| Department | Employees | Avg Sat | Avg Eng | Avg OT | Avg Burnout | Attrition % |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for _, r in ds.iterrows():
            lines.append(f"| {r['Department']} | {int(r['Employees'])} | {r['Avg_Satisfaction']:.2f} | {r['Avg_Engagement']:.1f} | {r['Avg_Overtime']:.1f} | {r['Avg_Burnout']:.1f} | {r['Attrition_Rate']:.1f}% |")
    return "\n".join(lines) + "\n"


def save_artifacts(df: pd.DataFrame, ml: Dict[str, Any]) -> None:
    """Persist the trained Logistic Regression pipeline and the two report files."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(ml["pipeline"], MODELS_DIR / "attrition_logistic_regression.joblib")
    (REPORTS_DIR / "cleaned_employee_data.csv").write_bytes(df.to_csv(index=False).encode("utf-8"))
    (REPORTS_DIR / "hr_insights_report.md").write_text(
        build_insights_report_md(df, generate_insights(df), generate_recommendations(df)),
        encoding="utf-8",
    )
