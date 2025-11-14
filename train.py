import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
import joblib
import warnings
import numpy as np

# Ignore warnings for cleaner output
warnings.filterwarnings("ignore")

print("Script started...")

# --- 1. Load Data ---
# Make sure 'creditcard.csv' is in the same folder as this script
try:
    df = pd.read_csv('creditcard.csv')
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found.")
    print("Please download the dataset and place it in the same directory.")
    exit()

# --- 2. Feature Engineering (from your notebook) ---
print("Performing feature engineering...")
# Convert 'Time' from seconds to hours
Delta_Time = pd.to_timedelta(df['Time'], unit='s')
df['Time_Hour'] = (Delta_Time.dt.components.hours).astype(int)
# Drop the original 'Time' column
df = df.drop('Time', axis=1)

# --- 3. Prepare Data for Model ---
# X contains all features (V1-V28, Amount, Time_Hour)
# y is the target variable (Class)
y = df['Class']
X = df.drop('Class', axis=1)

# Save the column order - this is important for the web app
model_columns = list(X.columns)
joblib.dump(model_columns, 'model_columns.joblib')
print(f"Model will be trained on these {len(model_columns)} features: {model_columns}")

# --- 4. Define and Train Model ---
print("Training model... (This may take a few minutes)")

# We use StratifiedKFold as you did in the notebook
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# This is the model your notebook concluded was best:
# LogisticRegressionCV with L2 (Ridge) penalty.
# It automatically performs cross-validation to find the best 'C' (regularization strength).
num_C = list(np.power(10.0, np.arange(-10, 10)))

model = LogisticRegressionCV(
    Cs=num_C,
    penalty='l2',
    scoring='roc_auc',
    cv=skf,
    random_state=42,
    max_iter=1000,
    fit_intercept=True,
    solver='newton-cg',
    n_jobs=-1  # Use all available CPU cores
)

# Train the model on the *entire* dataset
model.fit(X, y)

print("Model training complete.")
print(f"Best 'C' parameter found: {model.C_[0]}")
print(f"Best ROC-AUC score during CV: {model.scores_[1].mean(axis=0).max()}")

# --- 5. Save Model ---
joblib.dump(model, 'fraud_model.joblib')
print("Model saved successfully as 'fraud_model.joblib'")
