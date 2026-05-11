# CAR-PRICE-PREDICTOR-USING-MACHINE-LEARNING-
 Built a machine learning model to predict car prices using Linear Regression with features like mileage, fuel type, and year. Performed data preprocessing, EDA, and model evaluation (R² Score, MSE, MAE) to ensure accuracy.
# 🚗 Car Price Predictor — College Mini Project
### Linear Regression | Python | Machine Learning

---

## 📦 Install Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 📂 Dataset
**Name:** Vehicle Dataset from CarDekho  
**Source:** [Kaggle — Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)  
**File to download:** `car data.csv`  
**Place it in:** the same folder as `car_price_predictor.py`

> **No dataset?** No problem! The script includes a built-in sample dataset so it always runs.

---

## ▶️ How to Run
```bash
python car_price_predictor.py
```

---

## 📁 Project Output Files
| File | Description |
|------|-------------|
| `car_price_predictor.py` | Main Python script |
| `eda_plots.png` | 4 EDA visualisation charts |
| `correlation_heatmap.png` | Feature correlation heatmap |
| `actual_vs_predicted.png` | Model performance scatter plot |

---

## 🧠 How the Project Works

```
RAW DATA  →  PREPROCESSING  →  EDA  →  MODEL TRAINING  →  EVALUATION  →  PREDICT
```

| Step | What happens |
|------|-------------|
| **Load Data** | Read CSV using pandas |
| **Preprocess** | Drop Car_Name, create Car_Age, encode text columns |
| **EDA** | Visualise price distributions and feature relationships |
| **Split** | 80% train / 20% test using `train_test_split` |
| **Train** | Fit `LinearRegression` model on training data |
| **Evaluate** | Check R², MSE, MAE on test data |
| **Predict** | Enter your own car details → get estimated price |

---

## 📊 Features Used for Prediction
| Feature | Description |
|---------|-------------|
| Present_Price | Current ex-showroom price of the car |
| Kms_Driven | Total kilometres the car has run |
| Fuel_Type | Petrol / Diesel / CNG |
| Seller_Type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Number of previous owners (0–3) |
| Car_Age | How many years old the car is |

---

## 🎯 Model Used
**Linear Regression** — finds the best-fit straight line through the data to predict selling price.

---

## 📈 Typical Model Performance
| Metric | Meaning | Good Range |
|--------|---------|-----------|
| R² Score | % of price variation explained | ≥ 0.80 |
| RMSE | Average prediction error | Lower is better |
| MAE | Mean absolute error in Lakhs | Lower is better |
