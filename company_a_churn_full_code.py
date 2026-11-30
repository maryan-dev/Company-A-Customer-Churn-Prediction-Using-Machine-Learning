# Company A - Customer Churn: complete code (paste cells into the notebook or run as a script)
# Requires: pip install pandas numpy matplotlib seaborn scikit-learn xgboost
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report, RocCurveDisplay)
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_DIR = "telecom"   # folder containing Client.csv and Record.csv

# ---------- 1. Load and merge ----------
client = pd.read_csv(f"{DATA_DIR}/Client.csv", low_memory=False)
record = pd.read_csv(f"{DATA_DIR}/Record.csv", low_memory=False)
assert client["Customer_ID"].is_unique and record["Customer_ID"].is_unique
df = client.merge(record, on="Customer_ID", how="inner", validate="one_to_one")
print("Merged shape:", df.shape)

# ---------- 2. EDA ----------
print(df["churn"].value_counts())
print((df["churn"].value_counts(normalize=True) * 100).round(2))
missing = (df.isna().mean() * 100).sort_values(ascending=False)
print(missing.head(20))

candidate = ["eqpdays", "mou_Mean", "rev_Mean", "totmrc_Mean", "custcare_Mean", "change_mou"]
print(df.groupby("churn")[candidate].mean().T.rename(columns={0: "Stayed", 1: "Churned"}))

df["eqpdays_group"] = pd.qcut(df["eqpdays"], 4, duplicates="drop")
eqp_rate = df.groupby("eqpdays_group", observed=False)["churn"].mean() * 100
print(eqp_rate)
eqp_rate.plot(kind="bar", title="Churn rate by equipment-age quartile")
plt.ylabel("Churn rate (%)"); plt.tight_layout(); plt.show()

# ---------- 3. Features ----------
y = df["churn"].astype(int)
X = df.drop(columns=["Customer_ID", "churn", "eqpdays_group"]).copy()
X["eqpdays_per_tenure"] = X["eqpdays"] / X["months"].replace(0, np.nan)
X["usage_change_per_month"] = X["change_mou"] / 3
X["revenue_per_minute"] = X["rev_Mean"] / X["mou_Mean"].replace(0, np.nan)
X["customer_care_per_100_calls"] = 100 * X["custcare_Mean"] / X["totcalls"].replace(0, np.nan)

drop_cols = X.columns[X.isna().mean() > 0.45].tolist()
print("Dropped for >45% missing:", drop_cols)
X = X.drop(columns=drop_cols)
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ]), cat_cols),
])

# ---------- 4. Train / evaluate ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)

model = XGBClassifier(
    n_estimators=350, max_depth=5, learning_rate=0.05,
    subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
    reg_lambda=2, objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", random_state=RANDOM_STATE, n_jobs=4)
pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]
scores = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
}
print("\n**Model:** XGBoost Classifier")
print("**Split:** 70% training / 30% testing, stratified, random_state 42")
print(f"**Accuracy:** {scores['Accuracy']*100:.2f}%")
print(f"**ROC-AUC:** {scores['ROC-AUC']:.4f}")
print(f"**Precision:** {scores['Precision']*100:.2f}%")
print(f"**Recall:** {scores['Recall']*100:.2f}%")
print(f"**F1-score:** {scores['F1']:.4f}")

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt=",", cmap="Blues",
            xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("XGBoost confusion matrix"); plt.show()
RocCurveDisplay.from_predictions(y_test, y_prob)
plt.title("XGBoost ROC curve"); plt.show()
print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

# ---------- 5. Risk-ranked targeting ----------
ranked = pd.DataFrame({"actual": y_test.to_numpy(), "risk": y_prob}).sort_values("risk", ascending=False)
for share in [0.10, 0.20]:
    n = int(len(ranked) * share)
    sel = ranked.iloc[:n]
    print(f"Top {share:.0%}: n={n:,}; within-group churn={sel.actual.mean():.4f}; "
          f"share of all test churners captured={sel.actual.sum()/ranked.actual.sum():.4f}")

# ---------- 6. Illustrative business impact (scenario, not a forecast) ----------
top = int(len(ranked) * 0.10)
top_idx = ranked.index[:top]  # positional rows in the test set
avg_rev = X_test.loc[X_test.index[np.argsort(-y_prob)[:top]], "rev_Mean"].mean()
retained = 0.10 * top
gross = retained * avg_rev * 3
cost = top * 5
print(f"Avg monthly revenue (top 10%): {avg_rev:.2f}")
print(f"Gross retained: {gross:,.0f} | Campaign cost: {cost:,.0f} | Net: {gross - cost:,.0f}")
