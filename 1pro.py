# SMART STUDENT SAVINGS & EXPENSE ANALYSIS
# Project by: SHUBHAM

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# STEP 1: Create Sample Dataset
# -------------------------------

data = {
    "Income":         [5000, 6000, 4000, 7000, 8000, 4500, 6500, 5500, 7200, 4800],
    "Food":           [1500, 1800, 1200, 2000, 2200, 1300, 1700, 1600, 2100, 1400],
    "Travel":         [800,  900,  600,  1000, 1100, 700,  900,  850,  950,  750],
    "Entertainment":  [1200, 1500, 800,  1600, 1800, 900,  1400, 1300, 1500, 1000],
    "Shopping":       [700,  800,  500,  900,  1000, 600,  850,  750,  900,  650]
}

df = pd.DataFrame(data)

# Total expense = Food + Travel + Entertainment + Shopping
df["Total_Expense"] = df[["Food", "Travel", "Entertainment", "Shopping"]].sum(axis=1)

# Savings = Income - Total_Expense
df["Savings"] = df["Income"] - df["Total_Expense"]

print("==== STUDENT EXPENSE & SAVING DATA ====\n")
print(df)
print("\n========================================\n")

# -------------------------------
# STEP 2: Bar Chart - Savings
# -------------------------------

plt.figure(figsize=(8, 5))
plt.bar(df.index, df["Savings"])
plt.title("Student Savings Analysis")
plt.xlabel("Student Index")
plt.ylabel("Savings Amount")

# Top-left corner per SHUBHAM logo-style text
plt.text(
    0.02, 0.95, "SHUBHAM",
    transform=plt.gca().transAxes,
    fontsize=12,
    fontweight='bold',
    verticalalignment='top'
)

plt.tight_layout()
plt.show()

# -------------------------------
# STEP 3: Pie Chart - Avg Expense
# -------------------------------

avg_expense = df[["Food", "Travel", "Entertainment", "Shopping"]].mean()

plt.figure(figsize=(6, 6))
plt.pie(avg_expense, labels=avg_expense.index, autopct="%1.1f%%")
plt.title("Average Expense Distribution")

# Logo text again
plt.text(
    0.02, 0.95, "SHUBHAM",
    transform=plt.gca().transAxes,
    fontsize=12,
    fontweight='bold',
    verticalalignment='top'
)

plt.tight_layout()
plt.show()

# -------------------------------
# STEP 4: Savings Prediction (ML)
# -------------------------------

# X = Expenses, y = Savings
X = df[["Food", "Travel", "Entertainment", "Shopping"]]
y = df["Savings"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Predict savings for all students
df["Predicted_Savings"] = model.predict(X)

print("==== ACTUAL vs PREDICTED SAVINGS ====\n")
print(df[["Savings", "Predicted_Savings"]])
print("\n======================================\n")

# -------------------------------
# STEP 5: Saver Classification
# -------------------------------

def classify_saver(saving):
    if saving < 500:
        return "Poor Saver"
    elif saving <= 1500:
        return "Average Saver"
    else:
        return "Good Saver"

df["Saver_Category"] = df["Savings"].apply(classify_saver)

print("==== SAVER CATEGORY REPORT ====\n")
print(df[["Savings", "Saver_Category"]])
print("\n================================\n")

# -------------------------------
# STEP 6: Risk Detection
# -------------------------------

def risk_level(row):
    # Entertainment > 30% of income -> High Risk
    if row["Entertainment"] > 0.3 * row["Income"]:
        return "High Risk"
    # Savings < 500 -> Medium Risk
    elif row["Savings"] < 500:
        return "Medium Risk"
    else:
        return "Low Risk"

df["Risk_Level"] = df.apply(risk_level, axis=1)

# -------------------------------
# STEP 7: Personalized Recommendation
# -------------------------------

def recommendation(row):
    tips = []
    if row["Entertainment"] > 0.3 * row["Income"]:
        tips.append("Reduce entertainment expenses")
    if row["Shopping"] > 0.25 * row["Income"]:
        tips.append("Limit shopping budget")
    if row["Savings"] < 500:
        tips.append("Increase monthly savings")
    if not tips:
        tips.append("Good financial management")
    return ", ".join(tips)

df["Recommendation"] = df.apply(recommendation, axis=1)

# -------------------------------
# STEP 8: Final Report
# -------------------------------

print("======== FINAL STUDENT SAVING REPORT (SHUBHAM PROJECT) ========\n")
print(df[[
    "Income",
    "Food",
    "Travel",
    "Entertainment",
    "Shopping",
    "Total_Expense",
    "Savings",
    "Saver_Category",
    "Risk_Level",
    "Recommendation"
]])
print("\n===============================================================\n")
