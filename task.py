# ==========================================================
# TASK 4 – CLASSIFICATION WITH LOGISTIC REGRESSION
# Safe & Final Version (No Column Errors)
# ==========================================================

# -------------------------------
# 1. Import Libraries
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve, accuracy_score

# -------------------------------
# 2. Load Dataset
# -------------------------------
df = pd.read_csv("data.csv")

print("\nDataset Shape:", df.shape)
print("Columns:\n", df.columns)

# -------------------------------
# 3. Data Cleaning (SAFE)
# -------------------------------
# Remove unwanted columns safely
df.drop(columns=["id", "Unnamed: 32"], errors="ignore", inplace=True)

# Convert diagnosis column if needed
if df["diagnosis"].dtype == "object":
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

print("\nAfter Cleaning Shape:", df.shape)

# -------------------------------
# 4. Split Features & Target
# -------------------------------
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# -------------------------------
# 5. Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 7. Train Logistic Regression
# -------------------------------
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# -------------------------------
# 8. Predictions
# -------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# -------------------------------
# 9. Evaluation Metrics
# -------------------------------
cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nConfusion Matrix:\n", cm)
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("ROC-AUC  :", roc_auc)

# -------------------------------
# 10. Confusion Matrix Plot
# -------------------------------
plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# 11. ROC Curve
# -------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# -------------------------------
# 12. Threshold Tuning Example
# -------------------------------
threshold = 0.3
y_pred_new = (y_prob > threshold).astype(int)

print("\nUsing Threshold =", threshold)
print("New Precision:", precision_score(y_test, y_pred_new))
print("New Recall   :", recall_score(y_test, y_pred_new))

# -------------------------------
# 13. Sigmoid Function Example
# -------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

print("\nSigmoid(0) =", sigmoid(0))
print("Sigmoid(5) =", sigmoid(5))
print("Sigmoid(-5) =", sigmoid(-5))

print("\n✅ TASK 4 COMPLETED SUCCESSFULLY")
