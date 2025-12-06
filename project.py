import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ==============================
# SMART STUDENT SAVINGS PROJECT
# ==============================

print("=" * 60)
print("          SMART STUDENT SAVINGS & EXPENSE ANALYSIS")
print("                     CREATED BY: SHUBHAM")
print("=" * 60)

# STEP 1: Create Dataset (Sample)
data = {
    "Income":        [5000, 6000, 4000, 7000, 8000, 4500, 6500, 5500, 7200, 4800],
    "Food":          [1500, 1800, 1200, 2000, 2200, 1300, 1700, 1600, 2100, 1400],
    "Travel":        [ 800,  900,  600, 1000, 1100,  700,  900,  850,  950,  750],
    "Entertainment": [1200, 1500,  800, 1600, 1800,  900, 1400, 1300, 1500, 1000],
    "Shopping":      [ 700,  800,  500,  900, 1000,  600,  850,  750,  900,  650],
}

df = pd.DataFrame(data)

# Total expense & savings
df["Total_Expense"] = df[["Food", "Travel", "Entertainment", "Shopping"]].sum(axis=1)
df["Savings"] = df["Income"] - df["Total_Expense"]

print("\n--- RAW STUDENT DATA WITH SAVINGS ---\n")
print(df)

# STEP 2: Savings Bar Graph
plt.figure()
plt.bar(df.index, df["Savings"])
plt.title("Student Savings Analysis")
plt.xlabel("Student Index")
plt.ylabel("Savings Amount")

# SHUBHAM Logo (top corner)
plt.text(0.02, 0.95, "SHUBHAM",
         transform=plt.gca().transAxes,
         fontsize=12,
         fontweight='bold',
         verticalalignment='top')

plt.tight_layout()
plt.show()

# STEP 3: Expense Distribution Pie Chart
avg_expense = df[["Food", "Travel", "Entertainment", "Shopping"]].mean()

plt.figure()
plt.pie(avg_expense, labels=avg_expense.index, autopct="%1.1f%%")
plt.title("Average Expense Distribution")

plt.text(0.02, 0.95, "SHUBHAM",
         transform=plt.gca().transAxes,
         fontsize=12,
         fontweight='bold',
         verticalalignment='top')

plt.tight_layout()
plt.show()

# STEP 4: Savings Prediction (Linear Regression)
X = df[["Food", "Travel", "Entertainment", "Shopping"]]
y = df["Savings"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

df["Predicted_Savings"] = model.predict(X)

print("\n--- ACTUAL vs PREDICTED SAVINGS ---\n")
print(df[["Savings", "Predicted_Savings"]])

# STEP 5: Saver Classification
def classify_saver(saving: float) -> str:
    if saving < 500:
        return "Poor Saver"
    elif saving <= 1500:
        return "Average Saver"
    else:
        return "Good Saver"

df["Saver_Category"] = df["Savings"].apply(classify_saver)

print("\n--- SAVER CATEGORY ---\n")
print(df[["Savings", "Saver_Category"]])

# STEP 6: Risk Detection
def risk_level(row) -> str:
    if row["Entertainment"] > 0.3 * row["Income"]:
        return "High Risk"
    elif row["Savings"] < 500:
        return "Medium Risk"
    else:
        return "Low Risk"

df["Risk_Level"] = df.apply(risk_level, axis=1)

# STEP 7: Personalized Recommendations
def recommendation(row) -> str:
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

print("\n========== FINAL STUDENT SAVING REPORT (SHUBHAM) ==========\n")
print(df[["Income", "Savings", "Saver_Category", "Risk_Level", "Recommendation"]])

print("\nProject executed successfully in VS Code ✅")
