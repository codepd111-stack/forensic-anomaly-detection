import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# Loading the data
# ──────────────────────────────────────────────

# 284k transactions — this is a real dataset from a European bank (2013)
# The V1–V28 columns are PCA-transformed for privacy, so we can't read them
# directly. But Amount, Time, and Class are untouched and that's what matters most.

print("Loading dataset...")
df = pd.read_csv(r'creditcard.csv')
print(f"  {len(df):,} transactions loaded, {df.shape[1]} columns")


# ──────────────────────────────────────────────
# Quick look at what we're dealing with
# ──────────────────────────────────────────────

total = len(df)
fraud_count = df['Class'].sum()
legit_count = total - fraud_count

print(f"\n  Legitimate : {legit_count:,} ({legit_count/total*100:.2f}%)")
print(f"  Fraud      : {fraud_count:,} ({fraud_count/total*100:.2f}%)")
print(f"\n  Amount range: ${df['Amount'].min():.2f} — ${df['Amount'].max():.2f}")
print(f"  Avg amount : ${df['Amount'].mean():.2f}")

# One thing that immediately stands out — the dataset is extremely imbalanced.
# Only 0.17% of transactions are fraud. This is actually very realistic.
# Most anomaly detection work in the real world looks exactly like this.


# ──────────────────────────────────────────────
# Cleaning
# ──────────────────────────────────────────────

print("\nChecking for nulls...")
nulls = df.isnull().sum().sum()
print(f"  {nulls} null values — {'clean, nothing to fix' if nulls == 0 else 'fixing...'}")

# Convert Time from seconds to hours — easier to reason about
df['Hour'] = (df['Time'] / 3600).round(1)

# Amount looks skewed (a few very large transactions pull the mean up)
# Log-transforming it helps with detection later
df['Amount_log'] = np.log1p(df['Amount'])


# ──────────────────────────────────────────────
# Anomaly detection — three approaches
# ──────────────────────────────────────────────

print("\nRunning anomaly detection...")

# --- Z-Score ---
# Flags transactions where the amount is unusually far from the average.
# Threshold of 3 is standard — catches the really extreme ones.
mean_amt = df['Amount'].mean()
std_amt  = df['Amount'].std()
df['z_score'] = ((df['Amount'] - mean_amt) / std_amt).round(4)
df['flag_zscore'] = df['z_score'].abs() > 3

# --- IQR ---
# A bit more robust than Z-score because it's based on the middle 50% of data,
# so extreme values don't distort it. Picks up different things than Z-score.
Q1  = df['Amount'].quantile(0.25)
Q3  = df['Amount'].quantile(0.75)
IQR = Q3 - Q1
df['flag_iqr'] = df['Amount'] > (Q3 + 1.5 * IQR)
# Only flagging the upper end — a $0.01 transaction isn't suspicious on its own

# --- High-value fraud pattern ---
# Looking at actual fraud cases to see if there's an amount threshold worth using.
# Turns out fraud transactions tend to cluster below $2,500 (they avoid round numbers)
fraud_avg = df[df['Class'] == 1]['Amount'].mean()
df['flag_highval'] = (df['Amount'] > 1000) & (df['Amount'] < 2500)

# --- Combined risk score ---
df['risk_score'] = (
    df['flag_zscore'].astype(int) +
    df['flag_iqr'].astype(int) +
    df['flag_highval'].astype(int)
)

df['risk_label'] = df['risk_score'].map({
    0: 'Normal',
    1: 'Low Risk',
    2: 'Medium Risk',
    3: 'High Risk'
})

# How did we do against known fraud labels?
flagged     = df[df['risk_score'] >= 1]
true_pos    = flagged[flagged['Class'] == 1].shape[0]  # fraud we caught
false_pos   = flagged[flagged['Class'] == 0].shape[0]  # legit we flagged
missed      = df[(df['risk_score'] == 0) & (df['Class'] == 1)].shape[0]
precision   = true_pos / len(flagged) * 100 if len(flagged) > 0 else 0

print(f"\n  Z-Score flags    : {df['flag_zscore'].sum():,}")
print(f"  IQR flags        : {df['flag_iqr'].sum():,}")
print(f"  High-val flags   : {df['flag_highval'].sum():,}")
print(f"  Total flagged    : {len(flagged):,} ({len(flagged)/total*100:.1f}%)")
print(f"\n  Of the {fraud_count} known fraud cases:")
print(f"    Caught          : {true_pos} ({true_pos/fraud_count*100:.1f}%)")
print(f"    Missed          : {missed}")
print(f"    False positives : {false_pos:,}")
print(f"    Precision       : {precision:.1f}%")


# ──────────────────────────────────────────────
# Charts
# ──────────────────────────────────────────────

print("\nBuilding charts...")

sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'DejaVu Sans'

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor('#FAFAFA')
fig.suptitle('Credit Card Fraud — Forensic Transaction Analysis',
             fontsize=17, fontweight='bold', y=0.98, color='#1a1a2e')

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1. Amount distribution — fraud vs legit
ax1 = fig.add_subplot(gs[0, :2])
ax1.hist(df[df['Class']==0]['Amount'], bins=200, color='#3498db',
         alpha=0.5, label='Legitimate', density=True, range=(0, 2500))
ax1.hist(df[df['Class']==1]['Amount'], bins=80, color='#e74c3c',
         alpha=0.8, label='Fraud', density=True, range=(0, 2500))
ax1.set_title('Transaction Amount — Fraud vs Legitimate', fontweight='bold', fontsize=12)
ax1.set_xlabel('Amount ($)')
ax1.set_ylabel('Density')
ax1.legend(fontsize=10)
ax1.set_xlim(0, 2500)

# 2. Risk breakdown
ax2 = fig.add_subplot(gs[0, 2])
risk_counts = df['risk_label'].value_counts().reindex(['High Risk','Medium Risk','Low Risk','Normal'])
colors_risk = ['#e74c3c','#e67e22','#f1c40f','#2ecc71']
wedges, texts, autotexts = ax2.pie(
    risk_counts.values, labels=risk_counts.index,
    colors=colors_risk, autopct='%1.1f%%',
    startangle=90, pctdistance=0.75
)
for t in autotexts:
    t.set_fontsize(9)
ax2.set_title('Transaction Risk Breakdown', fontweight='bold', fontsize=12)

# 3. Fraud by hour of day
ax3 = fig.add_subplot(gs[1, 0])
fraud_by_hour = df[df['Class']==1].groupby(df['Hour'].astype(int) % 24).size()
ax3.fill_between(fraud_by_hour.index, fraud_by_hour.values, color='#e74c3c', alpha=0.5)
ax3.plot(fraud_by_hour.index, fraud_by_hour.values, color='#c0392b', linewidth=2)
ax3.set_title('Fraud Transactions by Hour', fontweight='bold', fontsize=12)
ax3.set_xlabel('Hour of Day')
ax3.set_ylabel('Fraud Count')
ax3.set_xticks(range(0, 24, 3))

# 4. Z-score distribution
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(df['z_score'].clip(-5, 15), bins=100, color='#9b59b6', alpha=0.7)
ax4.axvline(3, color='red', linestyle='--', linewidth=1.5, label='Z = 3 threshold')
ax4.axvline(-3, color='red', linestyle='--', linewidth=1.5)
ax4.set_title('Z-Score Distribution (Amount)', fontweight='bold', fontsize=12)
ax4.set_xlabel('Z-Score')
ax4.set_ylabel('Count')
ax4.legend(fontsize=9)

# 5. Fraud amount boxplot
ax5 = fig.add_subplot(gs[1, 2])
fraud_amounts  = df[df['Class']==1]['Amount']
legit_sample   = df[df['Class']==0]['Amount'].sample(500, random_state=42)
ax5.boxplot([legit_sample, fraud_amounts],
            labels=['Legitimate\n(sample)', 'Fraud'],
            patch_artist=True,
            boxprops=dict(facecolor='#3498db', alpha=0.6),
            medianprops=dict(color='#e74c3c', linewidth=2))
ax5.set_title('Amount Distribution\n(Fraud vs Legitimate)', fontweight='bold', fontsize=12)
ax5.set_ylabel('Amount ($)')
ax5.set_ylim(0, 1000)

plt.savefig('forensic_analysis_charts.png', dpi=150, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print("  Saved → forensic_analysis_charts.png")


# ──────────────────────────────────────────────
# Export to Excel
# ──────────────────────────────────────────────

print("\nExporting to Excel...")

export_cols = ['Time', 'Hour', 'Amount', 'z_score',
               'flag_zscore', 'flag_iqr', 'flag_highval',
               'risk_score', 'risk_label', 'Class']

flagged_export = df[df['risk_score'] >= 1][export_cols].copy()
flagged_export = flagged_export.sort_values(['risk_score','Amount'], ascending=[False, False])
flagged_export['Class'] = flagged_export['Class'].map({0: 'Legitimate', 1: '⚠ FRAUD'})

summary = pd.DataFrame({
    'Metric': [
        'Total Transactions',
        'Known Fraud Cases',
        'Fraud Rate',
        'Total Flagged by Model',
        'Fraud Cases Caught',
        'Fraud Cases Missed',
        'False Positives',
        'Precision',
        'Avg Amount (Fraud)',
        'Avg Amount (Legitimate)',
        'Max Transaction Amount',
    ],
    'Value': [
        f'{total:,}',
        f'{fraud_count}',
        f'{fraud_count/total*100:.2f}%',
        f'{len(flagged):,}',
        f'{true_pos}',
        f'{missed}',
        f'{false_pos:,}',
        f'{precision:.1f}%',
        f'${df[df["Class"]==1]["Amount"].mean():.2f}',
        f'${df[df["Class"]==0]["Amount"].mean():.2f}',
        f'${df["Amount"].max():.2f}',
    ]
})

output_path = 'Forensic_Anomaly_Report.xlsx'
with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    summary.to_excel(writer, sheet_name='Summary', index=False)
    flagged_export.to_excel(writer, sheet_name='Flagged Transactions', index=False)

# Style it
wb = load_workbook(output_path)

def style_ws(ws, header_hex):
    thin = Side(style='thin', color='DDDDDD')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor=header_hex)
        cell.font = Font(bold=True, color="FFFFFF", size=11)
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = border
    risk_col = next((i for i, c in enumerate(ws[1], 1) if c.value == 'risk_label'), None)
    fraud_col = next((i for i, c in enumerate(ws[1], 1) if c.value == 'Class'), None)
    palette = {'High Risk':'FCB4B4','Medium Risk':'FAD7A0','Low Risk':'FFF9C4','Normal':'D5F5E3'}
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = border
        if risk_col:
            val = ws.cell(row=row[0].row, column=risk_col).value
            color = palette.get(val, 'FFFFFF')
            for cell in row:
                cell.fill = PatternFill("solid", fgColor=color)
        if fraud_col:
            if ws.cell(row=row[0].row, column=fraud_col).value == '⚠ FRAUD':
                ws.cell(row=row[0].row, column=fraud_col).font = Font(bold=True, color='C0392B')
    for col in ws.columns:
        width = max((len(str(c.value)) if c.value else 0) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(width + 4, 28)

style_ws(wb['Summary'], '1F4E79')
style_ws(wb['Flagged Transactions'], 'C0392B')
wb.save(output_path)

print(f"  Saved → {output_path}")
print(f"  Flagged sheet : {len(flagged_export):,} rows")

print("\nDone.")
print(f"  {len(flagged):,} transactions flagged  |  {true_pos} real fraud caught  |  {precision:.1f}% precision")
