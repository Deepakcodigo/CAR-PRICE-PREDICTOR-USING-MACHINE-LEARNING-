
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD THE DATASET
# ─────────────────────────────────────────────────────────────
# Dataset: "Car data" from Kaggle
# Download link: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
# Save it as 'car data.csv' in the same folder as this script.

print("=" * 60)
print("       CAR PRICE PREDICTOR — Linear Regression")
print("=" * 60)

# Try to load real dataset; if not found, create a sample one
import os
dataset_path = "car data.csv"

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    print(f"\n✅ Dataset loaded from '{dataset_path}'")
else:
    print("\n⚠️  'car data.csv' not found. Using a built-in sample dataset.")
    print("   (Download the real dataset from the link above for better results)\n")

    # --- Sample dataset so the script always runs out-of-the-box ---
    np.random.seed(42)
    n = 300
    car_names = [
        "Maruti Swift", "Honda City", "Hyundai i20", "Toyota Innova",
        "Ford EcoSport", "Renault Kwid", "Tata Nexon", "Kia Seltos",
        "Mahindra XUV500", "Volkswagen Polo"
    ]
    df = pd.DataFrame({
        "Car_Name":        np.random.choice(car_names, n),
        "Year":            np.random.randint(2005, 2021, n),
        "Present_Price":   np.round(np.random.uniform(3.0, 25.0, n), 2),
        "Kms_Driven":      np.random.randint(5000, 150000, n),
        "Fuel_Type":       np.random.choice(["Petrol", "Diesel", "CNG"], n, p=[0.55, 0.40, 0.05]),
        "Seller_Type":     np.random.choice(["Dealer", "Individual"], n, p=[0.6, 0.4]),
        "Transmission":    np.random.choice(["Manual", "Automatic"], n, p=[0.75, 0.25]),
        "Owner":           np.random.choice([0, 1, 2, 3], n, p=[0.50, 0.30, 0.15, 0.05]),
    })
    # Selling price: realistic formula + noise
    df["Selling_Price"] = (
        df["Present_Price"] * 0.55
        - (2024 - df["Year"]) * 0.30
        - df["Kms_Driven"] / 50000
        + (df["Fuel_Type"] == "Diesel").astype(int) * 0.8
        - df["Owner"] * 0.5
        + np.random.normal(0, 0.8, n)
    ).clip(lower=0.5).round(2)

print(f"\n📊 Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\n🔍 First 5 rows:")
print(df.head())

# ─────────────────────────────────────────────────────────────
# STEP 2: DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(" STEP 2 — Data Preprocessing")
print("=" * 60)

# 2a. Check for missing values
print("\n📌 Missing values per column:")
print(df.isnull().sum())

# 2b. Drop the 'Car_Name' column — it's text and not useful for regression
df.drop(columns=["Car_Name"], inplace=True)
print("\n🗑️  Dropped 'Car_Name' column (not useful for prediction)")

# 2c. Create a new feature: Car Age (how old the car is)
df["Car_Age"] = 2024 - df["Year"]
df.drop(columns=["Year"], inplace=True)
print("✅ Created 'Car_Age' feature from 'Year'")

# 2d. Encode categorical variables using Label Encoding
#     Machine learning models need numbers, not text like "Petrol" or "Manual"
le = LabelEncoder()
categorical_cols = ["Fuel_Type", "Seller_Type", "Transmission"]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])
    print(f"✅ Encoded '{col}'")

print("\n📊 Dataset after preprocessing:")
print(df.head())
print("\n📈 Statistical Summary:")
print(df.describe().round(2))

# ─────────────────────────────────────────────────────────────
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(" STEP 3 — Exploratory Data Analysis (EDA)")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Car Price Predictor — EDA", fontsize=16, fontweight='bold')

# Plot 1: Selling Price Distribution
axes[0, 0].hist(df["Selling_Price"], bins=30, color="#4A90D9", edgecolor="white")
axes[0, 0].set_title("Distribution of Selling Price")
axes[0, 0].set_xlabel("Selling Price (Lakhs)")
axes[0, 0].set_ylabel("Count")

# Plot 2: Present Price vs Selling Price
axes[0, 1].scatter(df["Present_Price"], df["Selling_Price"],
                   alpha=0.5, color="#E67E22", edgecolors="white", linewidth=0.3)
axes[0, 1].set_title("Present Price vs Selling Price")
axes[0, 1].set_xlabel("Present Price (Lakhs)")
axes[0, 1].set_ylabel("Selling Price (Lakhs)")

# Plot 3: Kms Driven vs Selling Price
axes[1, 0].scatter(df["Kms_Driven"], df["Selling_Price"],
                   alpha=0.5, color="#2ECC71", edgecolors="white", linewidth=0.3)
axes[1, 0].set_title("Kms Driven vs Selling Price")
axes[1, 0].set_xlabel("Kilometres Driven")
axes[1, 0].set_ylabel("Selling Price (Lakhs)")

# Plot 4: Car Age vs Selling Price
axes[1, 1].scatter(df["Car_Age"], df["Selling_Price"],
                   alpha=0.5, color="#9B59B6", edgecolors="white", linewidth=0.3)
axes[1, 1].set_title("Car Age vs Selling Price")
axes[1, 1].set_xlabel("Car Age (Years)")
axes[1, 1].set_ylabel("Selling Price (Lakhs)")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=120, bbox_inches="tight")
plt.show()
print("📊 EDA plots saved as 'eda_plots.png'")

# Correlation Heatmap
plt.figure(figsize=(10, 7))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, linewidths=0.5, square=True,
            cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.show()
print("🗺️  Correlation heatmap saved as 'correlation_heatmap.png'")

# ─────────────────────────────────────────────────────────────
# STEP 4: SPLIT DATA INTO TRAINING & TESTING SETS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(" STEP 4 — Train-Test Split")
print("=" * 60)

# X = input features (everything except selling price)
# y = target variable (what we want to predict)
X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]

# 80% data for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ Training samples : {X_train.shape[0]}")
print(f"✅ Testing  samples : {X_test.shape[0]}")
print(f"✅ Features used    : {list(X.columns)}")

# ─────────────────────────────────────────────────────────────
# STEP 5: TRAIN THE LINEAR REGRESSION MODEL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(" STEP 5 — Training Linear Regression Model")
print("=" * 60)

model = LinearRegression()          # Create the model
model.fit(X_train, y_train)         # Train it on training data

print("\n✅ Model trained successfully!")

# Show feature coefficients (how much each feature affects price)
coeff_df = pd.DataFrame({
    "Feature":     X.columns,
    "Coefficient": model.coef_.round(4)
}).sort_values("Coefficient", ascending=False)

print("\n📌 Feature Coefficients (Impact on Selling Price):")
print(coeff_df.to_string(index=False))
print(f"\n📌 Model Intercept: {model.intercept_:.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 6: EVALUATE THE MODEL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(" STEP 6 — Model Evaluation")
print("=" * 60)

y_pred = model.predict(X_test)      # Predict on test data

r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\n📊 R² Score (Accuracy)     : {r2:.4f}  ({r2*100:.2f}%)")
print(f"📊 Mean Squared Error (MSE): {mse:.4f}")
print(f"📊 Root MSE (RMSE)         : {rmse:.4f}")
print(f"📊 Mean Absolute Error(MAE): {mae:.4f}")

if r2 >= 0.80:
    print("\n🎉 Great model! R² ≥ 0.80 — the model explains the data well.")
elif r2 >= 0.60:
    print("\n👍 Decent model. Consider feature engineering to improve further.")
else:
    print("\n⚠️  Model needs improvement. Try more features or a different algorithm.")

# --- Actual vs Predicted Plot ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="#3498DB", edgecolors="white", linewidth=0.3)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', linewidth=2, label="Perfect Prediction")
plt.xlabel("Actual Price (Lakhs)")
plt.ylabel("Predicted Price (Lakhs)")
plt.title(f"Actual vs Predicted Selling Price\n(R² = {r2:.4f})", fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.show()
print("📊 Actual vs Predicted plot saved as 'actual_vs_predicted.png'")


# STEP 7: SAMPLE PREDICTION RESULTS

print("\n" + "=" * 60)
print(" STEP 7 — Sample Prediction Results")
print("=" * 60)

results_df = X_test.copy()
results_df["Actual_Price"]    = y_test.values.round(2)
results_df["Predicted_Price"] = y_pred.round(2)
results_df["Error (Lakhs)"]   = (results_df["Predicted_Price"] - results_df["Actual_Price"]).round(2)

print("\n📋 First 10 Test Predictions:")
print(results_df.head(10).to_string(index=False))


# STEP 8: USER INPUT — PREDICT YOUR CAR'S PRICE
print("\n" + "=" * 60)
print(" STEP 8 — Predict Price for YOUR Car")
print("=" * 60)

def encode_fuel(f):
    """CNG=0, Diesel=1, Petrol=2 (alphabetical LabelEncoder order)"""
    mapping = {"cng": 0, "diesel": 1, "petrol": 2}
    return mapping.get(f.strip().lower(), 2)

def encode_seller(s):
    """Dealer=0, Individual=1"""
    return 0 if s.strip().lower() == "dealer" else 1

def encode_transmission(t):
    """Automatic=0, Manual=1"""
    return 0 if t.strip().lower() == "automatic" else 1

def predict_car_price():
    print("\nEnter your car details below:")
    print("(Press Ctrl+C at any time to exit)\n")
    try:
        present_price  = float(input("  Present/Showroom Price (in Lakhs, e.g. 8.5): "))
        kms_driven     = int(input("  Kilometres Driven (e.g. 45000): "))
        fuel_type      = input("  Fuel Type [Petrol / Diesel / CNG]: ")
        seller_type    = input("  Seller Type [Dealer / Individual]: ")
        transmission   = input("  Transmission [Manual / Automatic]: ")
        owner          = int(input("  Number of Previous Owners [0 / 1 / 2 / 3]: "))
        year           = int(input("  Year of Purchase (e.g. 2017): "))

        car_age = 2024 - year

        # Build input array in the same column order as training data
        input_data = np.array([[
            present_price,
            kms_driven,
            encode_fuel(fuel_type),
            encode_seller(seller_type),
            encode_transmission(transmission),
            owner,
            car_age
        ]])

        # Column names must match training features exactly
        input_df = pd.DataFrame(input_data, columns=X.columns)
        predicted_price = model.predict(input_df)[0]
        predicted_price = max(predicted_price, 0.1)   # price can't be negative

        print("\n" + "─" * 40)
        print(f"  🚗 Estimated Selling Price: ₹ {predicted_price:.2f} Lakhs")
        print("─" * 40)

    except ValueError:
        print("❌ Invalid input. Please enter numeric values where required.")
    except KeyboardInterrupt:
        print("\n👋 Exiting prediction mode.")

# Run the user-input predictor
predict_car_price()

print("\n" + "=" * 60)
print("    Project Complete! Check the saved .png files for plots.")
print("=" * 60)
