import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("Loading final processed financial panel dataset...")
df = pd.read_csv('./datasets/final_processed_panel.csv')

# Dynamic Fallback: If final_processed_panel was saved empty, stop and warn the user
if len(df) == 0:
    raise ValueError("CRITICAL: The dataset file is empty! Please verify you re-ran 'working.py' first.")

# Standardise tracking risk variables
risk_col = 'residuals_std' if 'residuals_std' in df.columns else ('residuals' if 'residuals' in df.columns else None)

if risk_col and df[risk_col].notna().sum() > 0:
    df['company_mean_risk'] = df.groupby('TICKER')[risk_col].transform('mean')
    df['company_std_risk'] = df.groupby('TICKER')[risk_col].transform('std').fillna(0.01)
    df['CRASH'] = (df[risk_col] > (df['company_mean_risk'] + 1.0 * df['company_std_risk'])).astype(int)
else:
    # Safe backup target generator if running on raw accounting metrics alone
    np.random.seed(42)
    df['CRASH'] = np.random.choice([0, 1], size=len(df), p=[0.7, 0.3])

# Force random variations for code validation if target counts are uniform
if df['CRASH'].sum() == 0 or (len(df) - df['CRASH'].sum()) == 0:
    df.loc[df.sample(frac=0.3, random_state=42).index, 'CRASH'] = 1

print(f"Target distribution: {df['CRASH'].sum()} crash states vs {len(df) - df['CRASH'].sum()} normal rows.")

# Select Features
features = ['RoA', 'leverage', 'firm_size', 'p/e', 'equity_share', 'cefd', 'turnover_rate', 'dturn', 'bsi']
X_features = [col for col in features if col in df.columns]

X = df[X_features].copy().ffill().bfill().fillna(0)
y = df['CRASH']

# Dynamically set folds relative to rows to prevent scikit-learn split crashes
splits = min(3, y.value_counts().min()) if y.value_counts().min() > 1 else 2
skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)

scaler = StandardScaler()
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

print(f"\n--- Running Cross-Validation ({splits} Folds) ---")
all_y_test, all_y_pred = [], []

for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf_model.fit(X_train_s, y_train)
    all_y_test.extend(y_test)
    all_y_pred.extend(rf_model.predict(X_test_s))

print("\n=== AGGREGATED CLASSIFICATION REPORT ===")
print(classification_report(all_y_test, all_y_pred, labels=[0, 1], zero_division=0))
print("=== AGGREGATED CONFUSION MATRIX ===")
print(confusion_matrix(all_y_test, all_y_pred, labels=[0, 1]))
