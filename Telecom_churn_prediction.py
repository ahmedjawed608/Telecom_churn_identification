import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import OrdinalEncoder

FILE_NAME = "telco_noisy_feedback_prep.csv"

if not os.path.exists(FILE_NAME):
    print("Error: Missing file.")
    exit()

df = pd.read_csv(FILE_NAME)

drop_cols = [c for c in ["Unnamed: 0", "customerID"] if c in df.columns]
df = df.drop(columns=drop_cols)
df = df.drop_duplicates()

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

missing = df.isnull().sum()
missing = missing[missing > 0]
if not missing.empty:
    print("Missing values found:\n", missing)
    df = df.dropna(subset=[c for c in missing.index if c != "CustomerFeedback"])

if not pd.api.types.is_numeric_dtype(df["Churn"]):
    df["Churn"] = df["Churn"].str.lower().map({"yes": 1, "no": 0})

binary_yes_no_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_yes_no_cols:
    df[col] = df[col].str.lower().map({"yes": 1, "no": 0})

df["gender"] = df["gender"].str.lower().map({"male": 1, "female": 0})

df["HasFeedback"] = df["HasFeedback"].astype(int)

contract_order = [['month-to-month', 'one year', 'two year']]
contract_encoder = OrdinalEncoder(categories=contract_order)
df["Contract"] = contract_encoder.fit_transform(df[["Contract"]].apply(lambda s: s.str.lower())).astype(int)

multi_cat_cols = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "PaymentMethod"
]
for col in multi_cat_cols:
    df[col] = df[col].str.lower()
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True, dtype=int)

if not pd.api.types.is_numeric_dtype(df["sentiment"]):
    df = pd.get_dummies(df, columns=["sentiment"], drop_first=True, dtype=int)

bad_keyword = "poor|slow|expensive|unreliable|drops|issue|billing"
df["bad_keyword"] = df["CustomerFeedback"].str.lower().str.contains(bad_keyword, na=False).astype(int)

df = df.drop(columns=["CustomerFeedback"])

x = df.drop(columns=["Churn"])
y = df["Churn"]
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.30, stratify=y)

param_grid = {
    'max_depth': list(range(1, 10)),
    'min_samples_split': [2, 4, 6]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    return_train_score=True
)
grid_search.fit(x_train, y_train)

y_pred = grid_search.predict(x_test)
accu = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accu * 100:.2f}%")
print(f"Best parameters: {grid_search.best_params_}")

churn_rate = y.mean() * 100
print(f"Churn rate in dataset: {churn_rate:.2f}%")

print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Not Churn", "Churn"]))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

importances = pd.Series(grid_search.best_estimator_.feature_importances_, index=x.columns)
print("\nTop 10 Feature Importances:\n", importances.sort_values(ascending=False).head(10))

plt.figure(figsize=(15, 7))
plot_tree(
    grid_search.best_estimator_,
    feature_names=list(x.columns),
    class_names=["Not Churn", "Churn"],
    filled=True,
    rounded=True,
    max_depth=3
)
plt.title("Optimized Decision Tree Graph")
plt.tight_layout()
plt.savefig("Plot_Tree.png", dpi=300)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Churn', 'Churn'],
    yticklabels=['Not Churn', 'Churn']
)
plt.title('Telecom Churn - Confusion Matrix Heatmap', fontsize=14)
plt.ylabel('Actual Labels', fontsize=12)
plt.xlabel('Predicted Labels', fontsize=12)
plt.tight_layout()
plt.savefig("Telecom_Churn_Heatmap.png")