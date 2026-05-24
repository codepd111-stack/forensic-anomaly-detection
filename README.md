# Forensic Transaction Analysis — Credit Card Fraud Detection

I came across this dataset from a European bank and wanted to see how far you could get with basic statistical methods before needing anything fancy like machine learning. The dataset has 284,807 real transactions from 2013. Only 492 of them are fraud — less than 0.2% of all activity, hiding in plain sight.

---

## What I did

The features V1–V28 are PCA-transformed for privacy, so I couldn't interpret them directly. I focused entirely on `Amount` and `Time` to build three detection methods:

- **Z-Score** — flags transactions more than 3 standard deviations from the mean amount
- **IQR** — catches outliers in the upper tail that Z-score sometimes misses
- **High-value pattern** — after looking at where fraud clusters by amount, transactions between $1,000–$2,500 showed a disproportionate fraud rate

Each transaction gets a risk score (0–3) based on how many methods flag it.

---

## Results

| Metric | Value |
|---|---|
| Total transactions | 284,807 |
| Known fraud cases | 492 (0.17%) |
| Total flagged | 31,904 (11.2%) |
| Real fraud caught | 91 of 492 (18.5%) |
| Amount range | $0.00 — $25,691.16 |
| Avg transaction amount | $88.35 |

The low precision (0.3%) is expected and worth being upfront about — when you're working only with transaction amounts and timing, you're throwing a wide net. The V1–V28 features hold the real signal, but they're anonymised. In a real audit setting, you'd have access to those raw features, and the precision would improve dramatically. This project was intentionally about seeing what's possible with the visible data alone.

---

## Charts

![Forensic Analysis](screenshots/forensic_analysis_charts.png)

One thing that stood out — fraud spikes significantly in the early hours of the morning, and fraud amounts tend to stay well below the dataset's maximum ($25,691), suggesting deliberate effort to stay under thresholds.

---

## Output files

Running the script produces:
- `Forensic_Anomaly_Report.xlsx` — summary sheet + all 31,904 flagged transactions, colour-coded by risk level
- `forensic_analysis_charts.png` — 5-panel visualisation

---

## How to run

```bash
pip install pandas numpy matplotlib seaborn openpyxl
python forensic_analysis.py
```

Make sure `creditcard.csv` is in the same folder. Dataset available on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

---

## Tools used

Python · pandas · numpy · matplotlib · seaborn · openpyxl
