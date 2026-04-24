# ============================================================
#   PROCRASTINATION PREDICTOR & PRODUCTIVITY COACH
#   Machine Learning Mini Project
#   Uses: Random Forest | Logistic Regression
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────
# STEP 1 : LOAD DATASET
# ─────────────────────────────────────────
print("=" * 55)
print("   PROCRASTINATION PREDICTOR & PRODUCTIVITY COACH")
print("=" * 55)

data = pd.read_csv("procrastination_data.csv")

print("\n📂  Dataset Loaded Successfully!")
print(f"    Shape : {data.shape[0]} rows × {data.shape[1]} columns")
print("\n🔍  First 5 Rows:")
print(data.head().to_string(index=False))

print("\n📊  Dataset Statistics:")
print(data.describe().round(2).to_string())

print(f"\n✅  Missing Values : {data.isnull().sum().sum()}")
print(f"✅  Class Balance  :")
counts = data["procrastination"].value_counts()
print(f"    Not Procrastinating (0) : {counts[0]}")
print(f"    Procrastinating     (1) : {counts[1]}")

# ─────────────────────────────────────────
# STEP 2 : PREPARE FEATURES & TARGET
# ─────────────────────────────────────────
feature_names = ["study_hours", "sleep_hours", "screen_time",
                 "assignments_due", "stress_level"]

X = data[feature_names]
y = data["procrastination"]

# ─────────────────────────────────────────
# STEP 3 : TRAIN-TEST SPLIT
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📦  Train-Test Split (80/20):")
print(f"    Training Samples : {X_train.shape[0]}")
print(f"    Testing  Samples : {X_test.shape[0]}")

# Scale features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────
# STEP 4 : TRAIN MODEL 1 — RANDOM FOREST
# ─────────────────────────────────────────
print("\n" + "─" * 55)
print("🌳  MODEL 1 : Random Forest Classifier")
print("─" * 55)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_accuracy    = accuracy_score(y_test, rf_predictions)

print(f"    Accuracy  : {rf_accuracy * 100:.2f}%")
print("\n    Classification Report:")
print(classification_report(y_test, rf_predictions,
      target_names=["Not Procrastinating", "Procrastinating"]))

# ─────────────────────────────────────────
# STEP 5 : TRAIN MODEL 2 — LOGISTIC REGRESSION
# ─────────────────────────────────────────
print("─" * 55)
print("📈  MODEL 2 : Logistic Regression")
print("─" * 55)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_predictions = lr_model.predict(X_test_scaled)
lr_accuracy    = accuracy_score(y_test, lr_predictions)

print(f"    Accuracy  : {lr_accuracy * 100:.2f}%")
print("\n    Classification Report:")
print(classification_report(y_test, lr_predictions,
      target_names=["Not Procrastinating", "Procrastinating"]))

# ─────────────────────────────────────────
# STEP 6 : MODEL COMPARISON
# ─────────────────────────────────────────
print("─" * 55)
print("🏆  MODEL COMPARISON")
print("─" * 55)
print(f"    Random Forest      : {rf_accuracy * 100:.2f}%")
print(f"    Logistic Regression: {lr_accuracy * 100:.2f}%")

best_model_name = "Random Forest" if rf_accuracy >= lr_accuracy else "Logistic Regression"
best_model      = rf_model        if rf_accuracy >= lr_accuracy else lr_model
best_scaler     = None            if rf_accuracy >= lr_accuracy else scaler
best_accuracy   = max(rf_accuracy, lr_accuracy)

print(f"\n    ✅  Best Model: {best_model_name} ({best_accuracy * 100:.2f}%)")

# ─────────────────────────────────────────
# STEP 7 : FEATURE IMPORTANCE (Bonus)
# ─────────────────────────────────────────
importances = rf_model.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

print("\n" + "─" * 55)
print("📌  FEATURE IMPORTANCE (Random Forest)")
print("─" * 55)
for rank, idx in enumerate(sorted_idx, 1):
    bar = "█" * int(importances[idx] * 50)
    print(f"    {rank}. {feature_names[idx]:<18} {bar}  ({importances[idx]:.4f})")

# ─────────────────────────────────────────
# STEP 8 : VISUALIZATIONS (Bonus)
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Procrastination Predictor — Analysis Dashboard",
             fontsize=15, fontweight="bold", y=1.01)

# --- Plot 1: Feature Importance ---
colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
axes[0].barh(
    [feature_names[i] for i in sorted_idx[::-1]],
    [importances[i]   for i in sorted_idx[::-1]],
    color=colors, edgecolor="white"
)
axes[0].set_title("Feature Importance\n(Random Forest)", fontweight="bold")
axes[0].set_xlabel("Importance Score")
axes[0].axvline(x=0.2, color="gray", linestyle="--", alpha=0.5, label="Baseline")

# --- Plot 2: Model Accuracy Comparison ---
model_names = ["Random Forest", "Logistic\nRegression"]
accuracies  = [rf_accuracy * 100, lr_accuracy * 100]
bar_colors  = ["#4e79a7", "#f28e2b"]
bars = axes[1].bar(model_names, accuracies, color=bar_colors,
                   edgecolor="white", width=0.4)
axes[1].set_ylim(0, 110)
axes[1].set_title("Model Accuracy Comparison", fontweight="bold")
axes[1].set_ylabel("Accuracy (%)")
for bar, acc in zip(bars, accuracies):
    axes[1].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1.5,
                 f"{acc:.1f}%", ha="center", va="bottom",
                 fontweight="bold", fontsize=11)

# --- Plot 3: Confusion Matrix (Random Forest) ---
cm = confusion_matrix(y_test, rf_predictions)
im = axes[2].imshow(cm, interpolation="nearest", cmap="Blues")
axes[2].set_title("Confusion Matrix\n(Random Forest)", fontweight="bold")
tick_marks = np.arange(2)
axes[2].set_xticks(tick_marks)
axes[2].set_yticks(tick_marks)
axes[2].set_xticklabels(["Not Proc.", "Proc."])
axes[2].set_yticklabels(["Not Proc.", "Proc."])
axes[2].set_xlabel("Predicted Label")
axes[2].set_ylabel("True Label")
for i in range(2):
    for j in range(2):
        axes[2].text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black",
                     fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig("procrastination_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊  Visualization saved as 'procrastination_analysis.png'")

# ─────────────────────────────────────────
# STEP 9 : PRODUCTIVITY COACH FUNCTION
# ─────────────────────────────────────────
def productivity_coach(study_hours, sleep_hours, screen_time,
                       assignments_due, stress_level):
    """
    Takes coach advice based on user inputs.
    Returns personalized tips if procrastination is predicted.
    """
    tips = []

    if screen_time > 5:
        tips.append("📵  Reduce screen time. Aim for under 3 hours/day.")
        tips.append("     ➤ Try app timers or grayscale mode on your phone.")

    if sleep_hours < 6:
        tips.append("😴  Improve your sleep. Aim for 7–8 hours nightly.")
        tips.append("     ➤ Avoid screens 30 minutes before bed.")

    if study_hours < 3:
        tips.append("📚  Increase study hours. Start with small 25-min sessions.")
        tips.append("     ➤ Use the POMODORO TECHNIQUE: 25 min study → 5 min break.")

    if stress_level > 7:
        tips.append("🧘  High stress detected! Try meditation or deep breathing.")
        tips.append("     ➤ Apps like Headspace or Calm can help.")

    if assignments_due >= 4:
        tips.append("📋  Too many assignments! Prioritize using the EISENHOWER MATRIX.")
        tips.append("     ➤ Urgent + Important → Do NOW. Others → Schedule or Delegate.")

    # Generic Pomodoro tip if none of the specific ones apply
    if not tips:
        tips.append("⏱️  Use the Pomodoro Technique: 25 min work → 5 min break.")
        tips.append("🎯  Set SMART goals (Specific, Measurable, Achievable, Relevant, Timed).")

    return tips

# ─────────────────────────────────────────
# STEP 10 : USER INPUT & PREDICTION
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  🎯  PREDICT YOUR PROCRASTINATION LEVEL")
print("=" * 55)
print("  Please enter your daily habits below.\n")

try:
    study_hours     = float(input("  📚  Study hours per day        (0–12): "))
    sleep_hours     = float(input("  😴  Sleep hours per night      (0–12): "))
    screen_time     = float(input("  📱  Screen time per day (hrs)  (0–16): "))
    assignments_due = int(input  ("  📋  Assignments due this week  (0–10): "))
    stress_level    = int(input  ("  😰  Stress level               (1–10): "))
except ValueError:
    print("\n  ⚠️  Invalid input detected. Using example values.")
    study_hours, sleep_hours, screen_time = 2.0, 5.0, 9.0
    assignments_due, stress_level = 4, 8

# Build input dataframe
user_data = pd.DataFrame([[study_hours, sleep_hours, screen_time,
                           assignments_due, stress_level]],
                         columns=feature_names)

# Predict using best model
if best_scaler:
    user_scaled = best_scaler.transform(user_data)
    prediction  = best_model.predict(user_scaled)[0]
    probability = best_model.predict_proba(user_scaled)[0]
else:
    prediction  = best_model.predict(user_data)[0]
    probability = best_model.predict_proba(user_data)[0]

prob_proc     = probability[1] * 100
prob_no_proc  = probability[0] * 100

# ─────────────────────────────────────────
# STEP 11 : DISPLAY RESULT
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  📊  PREDICTION RESULT")
print("=" * 55)
print(f"\n  Model Used  : {best_model_name}")
print(f"  Accuracy    : {best_accuracy * 100:.2f}%\n")

print(f"  Your Input Summary:")
print(f"    Study Hours     : {study_hours} hrs")
print(f"    Sleep Hours     : {sleep_hours} hrs")
print(f"    Screen Time     : {screen_time} hrs")
print(f"    Assignments Due : {assignments_due}")
print(f"    Stress Level    : {stress_level}/10")

print(f"\n  Confidence Scores:")
print(f"    🟢  Not Procrastinating : {prob_no_proc:.1f}%")
print(f"    🔴  Procrastinating     : {prob_proc:.1f}%")

print()
if prediction == 1:
    print("  ─" * 28)
    print("  🚨  RESULT : YOU ARE LIKELY TO PROCRASTINATE!")
    print("  ─" * 28)
    print("\n  🎯  PRODUCTIVITY COACH TIPS FOR YOU:\n")
    tips = productivity_coach(study_hours, sleep_hours, screen_time,
                              assignments_due, stress_level)
    for tip in tips:
        print(f"  {tip}")
    print("\n  💬  Remember: 'You don't have to be great to start,")
    print("       but you have to start to be great.' — Zig Ziglar")
else:
    print("  ─" * 28)
    print("  ✅  RESULT : GREAT JOB! YOU ARE NOT PROCRASTINATING!")
    print("  ─" * 28)
    print("\n  🌟  Keep up these excellent habits:")
    print("  🎯  Maintain your study schedule.")
    print("  😴  Keep prioritizing good sleep.")
    print("  📵  Limit screen time to stay focused.")
    print("  🏃  Stay active — exercise boosts productivity!")
    print("\n  💬  'Success is the sum of small efforts, repeated day in and day out.'")
    print("       — Robert Collier")

print("\n" + "=" * 55)
print("  Project: Procrastination Predictor & Productivity Coach")
print("  Built with: Python | scikit-learn | pandas | matplotlib")
print("=" * 55)
