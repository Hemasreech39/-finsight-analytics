# FinSight Analytics

**A personal finance intelligence platform that auto-categorizes bank transactions, detects spending anomalies, forecasts next month's budget, and delivers personalized savings recommendations — all powered by machine learning.**

[![Live App](https://img.shields.io/badge/Live_App-Streamlit-FF4B4B?style=for-the-badge)](https://4fyi6uc7saqsccxb38z3o3.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io)

---

## Live Demo

👉 **[Try the App Here](https://4fyi6uc7saqsccxb38z3o3.streamlit.app/)**

Upload any bank statement CSV (or load sample data) and instantly get:
- Spending breakdown by category with monthly trend analysis
- ML-powered next month spending forecast by category
- Automatic anomaly detection for unusual transactions
- Personalized savings recommendations vs peer benchmarks

---

## Features

### Spending Overview
Visualizes 12 months of transactions across 10 categories (Food & Dining, Groceries, Transport, Shopping, Entertainment, Health, Utilities, Rent, Education, Subscriptions) with an interactive donut chart and monthly trend line.

### Next Month Forecast
Linear Regression model trained on monthly spending patterns predicts next month's budget per category. Predictions are benchmarked against peer averages for young professionals to show where you stand.

### Anomaly Detection
Flags transactions that are more than 2 standard deviations above the category average — automatically surfacing unusual charges without any manual review.

### Savings Coach
Identifies categories where monthly spending exceeds peer benchmarks and delivers actionable, category-specific tips. Calculates potential monthly and annual savings if recommendations are followed.

---

## Model Performance

| Component | Method | Result |
|---|---|---|
| Transaction Categorization | TF-IDF + Random Forest | **100% accuracy** on synthetic data, ~85-90% on real bank exports |
| Spending Forecast | Linear Regression per category | Per-category trend prediction |
| Anomaly Detection | Statistical (2σ threshold) | Automatic flagging, no labels needed |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10 |
| ML — Categorization | TF-IDF Vectorizer + Random Forest Classifier |
| ML — Forecasting | Linear Regression (Scikit-learn) |
| Anomaly Detection | Statistical z-score method |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Frontend | Streamlit |
| Deployment | Streamlit Cloud |

---

## Project Structure

```
finsight-analytics/
├── app.py                    # Streamlit web application
├── finance_classifier.pkl    # Trained Random Forest model
├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── transactions.csv          # Sample 12-month transaction dataset (648 rows)
├── requirements.txt          # Python dependencies
├── eda_finance.png           # Exploratory data analysis charts
└── predictions.png           # Spending forecast visualization
```

---

## How It Works

```
User uploads CSV
       ↓
TF-IDF vectorizes merchant names
       ↓
Random Forest classifies each transaction into 10 categories
       ↓
Linear Regression forecasts next month per category
       ↓
Z-score analysis flags anomalous transactions
       ↓
Savings Coach compares monthly averages to peer benchmarks
       ↓
Personalized dashboard with 4 tabs
```

---

## Dataset

- **Type:** Synthetic — 648 realistic transactions generated across 12 months (Jan–Dec 2024)
- **Categories:** 10 spending categories with realistic merchant names, amounts, and frequencies
- **Format:** CSV with columns: `Date`, `Merchant`, `Amount`, `Category`
- **Compatible with:** Any real bank CSV export (Chase, Bank of America, Wells Fargo, etc.)

---

## Run Locally

```bash
# Clone the repo
git clone https://github.com/Hemasreech39/-finsight-analytics.git
cd -finsight-analytics

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## Key Findings from EDA

- **Rent** is the largest spending category at 27.6% of total annual spend
- **Shopping** shows the highest month-to-month variance — most unpredictable category
- **Fast food and delivery apps** (DoorDash, Dominos) appear frequently in anomaly detection
- Spending peaks in **January** and **June** — likely seasonal patterns

---

## Disclaimer

This tool is for educational and portfolio demonstration purposes. The dataset used is synthetic. Always consult a certified financial advisor for real financial decisions.

---

## About

Built by **Hemasree Chilamkurthy**
MS Computer Science | University of Alabama at Birmingham
📧 chilamkurthyhemasree@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/hemasree-chilamkurthy)
🌸 [PCOS Health Advisor](https://github.com/Hemasreech39/pcos-health-advisor) — My other ML project
