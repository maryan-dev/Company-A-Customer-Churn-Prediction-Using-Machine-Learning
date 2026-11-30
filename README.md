<div align="center">

# 📉 Company A — Customer Churn

**Predicting which telecom customers are about to leave, and what to do about it.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-EB5B25)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.6951-2E7D32)
![Account](https://img.shields.io/badge/Account-MaryanDev01-6A1B9A)

[Overview](#-overview) · [Package Contents](#-package-contents) · [Quick Start](#-quick-start) · [Results](#-results) · [Before Submission](#-before-submission) · [Notes](#-notes)

</div>

---

## 🔎 Overview

This is the final assignment package for **Company A – Customer Churn**. It contains a reproducible notebook, a full end-to-end script, an editable presentation, and a written report, all built on the same pipeline: an **XGBoost** classifier trained on the telecom client and record data.

> **Account name:** `MaryanDev01`

---

## 📦 Package Contents

| File | What it is |
|------|------------|
| `MaryanDev01_Company_A_Customer_Churn.ipynb` | 📓 Reproducible notebook |
| `company_a_churn_full_code.py` | 🐍 Full end-to-end script (same pipeline, prints metrics from the run) |
| `MaryanDev01_Company_A_Customer_Churn_Proposal.pptx` | 🎞️ Editable 13-slide presentation |
| `MaryanDev01_Company_A_Customer_Churn_Proposal.pdf` | 📄 13-slide PDF |
| `MaryanDev01_Company_A_Customer_Churn_Report.pdf` | 📝 2-page written report |
| `telecom/` | 📂 Put `Client.csv` and `Record.csv` here (from the course ZIP) |
| `requirements.txt` | 📌 Python dependencies |

```text
.
├── MaryanDev01_Company_A_Customer_Churn.ipynb
├── company_a_churn_full_code.py
├── MaryanDev01_Company_A_Customer_Churn_Proposal.pptx
├── MaryanDev01_Company_A_Customer_Churn_Proposal.pdf
├── MaryanDev01_Company_A_Customer_Churn_Report.pdf
├── requirements.txt
└── telecom/
    ├── Client.csv      ← add from course ZIP
    └── Record.csv      ← add from course ZIP
```

---

## 🚀 Quick Start

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Add the data**

Copy `Client.csv` and `Record.csv` from the course ZIP into the `telecom/` folder.

**3. Run it** (pick one)

```bash
# Option A: open the notebook and choose "Run All"
jupyter notebook MaryanDev01_Company_A_Customer_Churn.ipynb

# Option B: run the full script
python company_a_churn_full_code.py
```

---

## 📊 Results

Model: **XGBoost** · Split: **70/30 stratified** · `random_state = 42`

| Metric | Score |
|--------|------:|
| Accuracy | **63.82%** |
| ROC-AUC | **0.6951** |
| Precision | **63.09%** |
| Recall | **65.04%** |
| F1 | **0.6405** |

> ⚠️ These numbers come from the notebook run. If you re-run and get different values, update the slides and report so everything matches.

---


## 📝 Notes

- The **financial impact** shown in the deliverables is an **illustrative scenario**, not measured profit.
- Company A's **country** and **churn reasons** are not supplied in the data, so no claims are made about them.

---

<div align="center">

Made by **MaryanDev01** 💜

</div>
