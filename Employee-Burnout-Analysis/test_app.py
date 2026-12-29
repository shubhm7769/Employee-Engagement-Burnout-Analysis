"""Automated pytest suite for the simplified Employee Burnout Analysis project."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import utils


def test_dataset_valid_1000_rows():
    df = utils.load_data()
    assert df.shape == (1000, len(utils.REQUIRED_COLS))
    assert list(df.columns) == utils.REQUIRED_COLS
    assert df["Employee_ID"].nunique() == 1000
    with pytest.raises(FileNotFoundError):
        utils.load_data(ROOT / "missing_file.csv")


def test_data_cleaning_pipeline():
    raw = utils.load_data().head(30).copy()
    dirty = pd.concat([raw, raw.iloc[[0, 1]]], ignore_index=True)
    dirty.loc[2, "Job_Satisfaction"] = None
    dirty.loc[3, "Burnout_Score"] = 140.0
    dirty.loc[4, "Attrition"] = " yes "
    clean, q = utils.clean_data(dirty)
    assert q["dup_ids"] == 2
    assert q["cleaned_rows"] == 30
    assert q["missing_after"] == 0
    assert q["clipped"] >= 1
    assert clean["Burnout_Score"].max() <= 100.0


def test_filters_kpis_and_insights():
    df, _ = utils.clean_data(utils.load_data())
    eng = utils.filter_data(df, departments=["Engineering"])
    assert not eng.empty
    assert utils.compute_kpis(eng)["total"] == len(eng)
    assert utils.compute_kpis(utils.filter_data(df, departments=["None"]))["total"] == 0
    insights = utils.generate_insights(df)
    assert any("causation" in d.lower() for _, d in insights)
    assert len(utils.generate_recommendations(df)) == 5
    report = utils.build_insights_report_md(df, insights, utils.generate_recommendations(df))
    assert "HR Insights Report" in report and "synthetic" in report.lower()


def test_logistic_regression_model_no_leakage():
    df, _ = utils.clean_data(utils.load_data())
    ml = utils.train_logistic_regression(df, random_state=42)
    assert ml["model_name"] == "Logistic Regression"
    assert "Employee_ID" not in ml["features"]
    assert "Attrition" not in ml["features"]
    assert 0.0 <= ml["metrics"]["ROC-AUC"] <= 1.0
    assert sum(sum(r) for r in ml["confusion_matrix"]) == 200
    label, prob, risk = utils.predict_attrition(ml["pipeline"], df.iloc[0][ml["features"]].to_dict())
    assert label in {"Yes", "No"} and 0.0 <= prob <= 1.0 and risk in {"Low", "Moderate", "High"}


def test_streamlit_app_renders_cleanly():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    at.sidebar.multiselect[0].set_value(["Security Research"])
    at.run()
    assert not at.exception, at.exception
    assert len(at.sidebar.multiselect[2].options) == 3
