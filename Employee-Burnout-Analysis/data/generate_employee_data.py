"""Reproducible 1,000-record synthetic employee CSV generator (demo data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEPTS = {
    "Engineering": (0.24, [("Software Engineer", 128000), ("Senior Software Engineer", 162000), ("Staff Engineer", 198000), ("DevOps Engineer", 138000)], 44.5, 0.5),
    "Security Research": (0.15, [("Security Analyst", 122000), ("Threat Researcher", 158000), ("Vulnerability Engineer", 150000)], 46.2, 0.8),
    "Cloud & Infrastructure": (0.12, [("Platform Engineer", 138000), ("SRE", 155000), ("Cloud Architect", 185000)], 45.4, 0.6),
    "Sales & GTM": (0.15, [("Account Executive", 142000), ("Sales Engineer", 152000), ("Regional Sales Manager", 188000)], 46.8, 0.8),
    "Customer Support": (0.12, [("Support Engineer", 96000), ("Technical Account Manager", 124000), ("Escalation Engineer", 132000)], 45.8, 0.9),
    "Product Management": (0.08, [("Product Manager", 148000), ("Senior Product Manager", 178000)], 44.0, 0.3),
    "Finance & Operations": (0.08, [("Financial Analyst", 104000), ("Operations Manager", 128000), ("FP&A Analyst", 112000)], 41.8, -0.1),
    "People & HR": (0.06, [("HR Business Partner", 118000), ("Talent Specialist", 96000)], 40.6, -0.3),
}


def generate_employee_data(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(DEPTS.keys())
    probs = np.array([DEPTS[d][0] for d in names])
    probs /= probs.sum()

    dept = rng.choice(names, n_rows, p=probs)
    gender = rng.choice(["Female", "Male", "Non-Binary", "Prefer not to say"], n_rows, p=[0.40, 0.53, 0.04, 0.03])
    age = np.clip(np.round(rng.normal(35.5, 8.2, n_rows)), 22, 62).astype(int)
    tenure = np.round(np.minimum(rng.gamma(2.1, 2.3, n_rows) + 0.2, np.minimum(20.0, np.maximum(0.5, age - 21))), 1)

    role, sal, wh, shift = [], np.zeros(n_rows), np.zeros(n_rows), np.zeros(n_rows)
    for i, d in enumerate(dept):
        _, roles, m_wh, s = DEPTS[d]
        title, base = roles[int(rng.integers(len(roles)))]
        role.append(title)
        v = rng.normal(base * (1 + 0.024 * tenure[i]), base * 0.11)
        sal[i] = np.clip(v * (rng.uniform(1.25, 1.40) if rng.random() < 0.025 else 1.0), 68000, 310000)
        wh[i] = rng.normal(m_wh, 5.2) + (rng.uniform(5, 10) if rng.random() < 0.03 else 0.0)
        shift[i] = s

    sal = np.round(sal, -2).astype(int)
    wh = np.round(np.clip(wh, 32.0, 65.0), 1)
    ot = np.round(np.clip(np.maximum(0.0, wh - 40.0) + rng.normal(0.6, 1.7, n_rows), 0.0, 25.0), 1)
    mgr = np.round(np.clip(rng.normal(3.45, 0.85, n_rows) - 0.15 * shift, 1.0, 5.0), 2)
    growth = np.round(np.clip(rng.normal(3.25, 0.88, n_rows) - 0.02 * np.maximum(0, tenure - 6), 1.0, 5.0), 2)
    train = np.round(np.clip(rng.normal(40, 16, n_rows) + 5 * (growth - 3), 0, 120)).astype(int)
    wlb = np.round(np.clip(4.35 - 0.068 * np.maximum(0, wh - 38) - 0.052 * ot + 0.24 * (mgr - 3) + rng.normal(0, 0.72, n_rows), 1.0, 5.0), 2)
    stress = np.round(np.clip(3.8 + 0.125 * np.maximum(0, wh - 38) + 0.115 * ot - 0.45 * (wlb - 3) - 0.35 * (mgr - 3) + 0.75 * shift + rng.normal(0, 1.45, n_rows), 1.0, 10.0), 1)
    sal_z = (sal - sal.mean()) / (sal.std() + 1e-9)
    sat = np.round(np.clip(3.35 + 0.28 * (mgr - 3) + 0.25 * (growth - 3) + 0.22 * (wlb - 3) - 0.12 * (stress - 5) + 0.12 * sal_z + rng.normal(0, 0.62, n_rows), 1.0, 5.0), 2)
    burn = np.round(np.clip(42 + 4.4 * (stress - 5) + 1.05 * ot - 4.5 * (wlb - 3) - 3.8 * (sat - 3.2) - 3.2 * (mgr - 3.2) + rng.normal(0, 11.5, n_rows), 0.0, 100.0), 1)
    eng = np.round(np.clip(66 + 6.8 * (sat - 3.2) + 3.8 * (mgr - 3.2) + 3.5 * (growth - 3.1) - 0.20 * (burn - 45) + rng.normal(0, 9.5, n_rows), 0.0, 100.0), 1)
    abs_d = rng.poisson(np.clip(2.3 + 0.05 * np.maximum(0, burn - 32) + 0.22 * np.maximum(0, stress - 5), 1.0, 14.0))
    abs_d = np.clip(np.where(rng.random(n_rows) < 0.025, abs_d + rng.integers(5, 13, n_rows), abs_d), 0, 28).astype(int)
    logit = -1.75 + 0.036 * (burn - 50) - 0.65 * (sat - 3.2) - 0.025 * (eng - 65) + 0.065 * np.maximum(0, ot - 6) - 0.35 * (growth - 3.2) - 0.26 * (mgr - 3.2) - 0.06 * np.minimum(tenure, 6) - 0.18 * sal_z + rng.normal(0, 0.65, n_rows)
    attr = np.where(rng.random(n_rows) < 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))), "Yes", "No")

    return pd.DataFrame({
        "Employee_ID": [f"EMP-{i:04d}" for i in range(1, n_rows + 1)],
        "Age": age, "Gender": gender, "Department": dept, "Job_Role": role, "Salary": sal,
        "Years_At_Company": tenure, "Work_Hours": wh, "Overtime_Hours": ot,
        "Job_Satisfaction": sat, "Work_Life_Balance": wlb, "Engagement_Score": eng,
        "Stress_Level": stress, "Burnout_Score": burn, "Absenteeism_Days": abs_d,
        "Training_Hours": train, "Manager_Support": mgr, "Career_Growth": growth, "Attrition": attr,
    })


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "employee_data.csv"
    df = generate_employee_data(1000, 42)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} records ({len(df.columns)} cols) to {out} | Attrition: {(df['Attrition']=='Yes').mean()*100:.1f}% | High Burnout: {(df['Burnout_Score']>=65).mean()*100:.1f}%")
