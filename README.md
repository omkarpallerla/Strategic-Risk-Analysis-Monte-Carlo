# 🎲 Strategic Investment & Risk Analysis (Monte Carlo + Power BI)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Power BI](https://img.shields.io/badge/Power_BI-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

> **Investment decision modeling using Bayesian Decision Trees + 10,000-iteration Monte Carlo Simulation — with a Power BI scenario dashboard for C-suite capital allocation decisions.**

---

## 📌 Business Overview

GreenFleet Motors faced two high-stakes decisions under uncertainty:
1. **Resource Acquisition** — Invest $12M in a Lithium mining site (Rich / Moderate / Dry yield)
2. **Capacity Planning** — Determine optimal EV plant size given volatile 5-year demand forecasts

The analysis outputs feed a **Power BI executive scenario dashboard** where the CFO team adjusts demand assumptions and sees NPV distributions update live.

---

## 📊 Methodology

**Part 1: Decision Trees + Bayesian Inference**
```
Prior: P(Rich)=0.25, P(Moderate)=0.45, P(Dry)=0.30
Survey Cost: $0.3M | EVPI: $0.45M | EVSI: $0.17M
Decision: Skip survey (cost > EVSI) → invest directly
```

**Part 2: Monte Carlo Simulation (10,000 iterations)**

| Parameter | Distribution |
|-----------|-------------|
| Annual Demand | Normal(28,000, 2,500) |
| YoY Demand Growth | Correlated Normal (r=0.65) |

---

## 📈 Key Results

| Capacity | Expected 5Y Profit | P(Loss) |
|----------|-------------------|---------|
| 20,000 | $612M | 3% |
| **30,000** | **$883M** | **8%** |
| 35,000 | $841M | 19% |
| 40,000 | $752M | 31% |

**Optimal: 30,000 units** — highest expected profit with acceptable downside risk. Capacity beyond 35k shows a "cliff edge" — dramatic loss probability increase without proportional upside.

---

## 🛠 Tools & Stack

| Category | Tools |
|----------|-------|
| Simulation | Python (NumPy, SciPy), Excel @RISK |
| Decision Trees | PrecisionTree logic in Python |
| Visualization | Plotly (tornado charts, histograms) |
| BI Output | CSV → Power BI Scenario Dashboard |

---

## 📂 Repository Structure

```
Strategic-Risk-Analysis-Monte-Carlo/
├── monte_carlo_analysis.py
├── notebooks/01_Decision_Tree_Bayesian.ipynb
├── outputs/                 # simulation_results.csv, monte_carlo_analysis.png
├── analytics_dashboard.html
└── requirements.txt
```

---

## 🚀 How to Run

```bash
git clone https://github.com/omkarpallerla/Strategic-Risk-Analysis-Monte-Carlo.git
cd Strategic-Risk-Analysis-Monte-Carlo
pip install -r requirements.txt
jupyter notebook notebooks/01_Decision_Tree_Bayesian.ipynb
```

---


## 🧪 Data & Reproducibility

The case inputs (prices, costs, demand distribution) in `monte_carlo_analysis.py` are **illustrative stand-ins** for the GreenFleet case data, and the Python model is a simplified re-implementation of the original @RISK / PrecisionTree analysis. Running it gives a different NPV scale and (with these inputs) a decision to buy the survey, but the same shape of conclusion: 30,000 units is the best capacity and returns fall beyond 35,000. The $883M expected profit and loss probabilities above are from the original @RISK model.

---

<div align="center">
  <sub><a href="https://github.com/omkarpallerla">Omkar Pallerla</a> · MS Business Analytics, ASU · Business Intelligence Analyst · Google Cloud | Azure | Databricks | Snowflake Certified</sub>
</div>