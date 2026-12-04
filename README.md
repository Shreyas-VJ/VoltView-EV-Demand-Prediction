# ⚡ VoltView – EV Charging Station Demand Prediction

**Predicting hourly electric vehicle charging energy demand using Machine Learning.**

VoltView is a machine learning-based project that analyzes historical EV charging transactions and predicts hourly energy demand for individual charging stations. It combines data preprocessing, feature engineering, machine learning models, and an interactive 3D dashboard built using Streamlit and Plotly.

## 🚀 Project Overview

As electric vehicle adoption increases, understanding charging demand becomes important for efficient energy planning and charging infrastructure management.

VoltView uses historical charging transaction data to identify demand patterns and predict hourly energy consumption. The results are presented through an interactive dashboard that helps users explore historical trends and model predictions.

## ✨ Key Features

- **Data Preprocessing:** Cleans and prepares historical EV charging transaction data.
- **Feature Engineering:** Extracts useful time-based features such as hour, day, and month.
- **Machine Learning:** Trains and evaluates multiple regression algorithms.
- **Model Comparison:** Compares models using MAE, RMSE, and R².
- **Demand Prediction:** Predicts hourly charging energy demand in kWh.
- **3D Visualization:** Interactive 3D charts for exploring charging demand patterns.
- **Interactive Dashboard:** Displays insights and predictions through Streamlit.

## 🧠 Machine Learning Models

The project implements three regression algorithms:

| Model | Purpose |
|---|---|
| Linear Regression | Establishes a baseline prediction |
| Random Forest Regressor | Captures nonlinear patterns using multiple decision trees |
| Gradient Boosting Regressor | Improves predictions through sequential model learning |

### Evaluation Metrics

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

The model with the lowest test-set MAE is selected as the best-performing model.

## 🏗️ Project Architecture

```text
Historical EV Charging Dataset
             |
             v
      Data Collection
             |
             v
      Data Preprocessing
             |
             v
      Feature Engineering
             |
             v
   Hourly Demand Aggregation
             |
             v
   Chronological Train-Test Split
             |
             v
       Model Training
             |
     +-------+-------+
     |       |       |
     v       v       v
 Linear   Random   Gradient
Regression Forest  Boosting
     |       |       |
     +-------+-------+
             |
             v
      Model Evaluation
       MAE / RMSE / R²
             |
             v
      Best Model Selection
             |
             v
      Demand Prediction
             |
             v
      VoltView Dashboard
```

## 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Streamlit | Interactive web dashboard |
| Plotly | Interactive and 3D visualizations |
| Joblib | Model serialization |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
EV-Charging-Station-Demand/
│
├── dashboard/
│   └── app.py
│
├── dataset/
│
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train_model.py
│
├── download_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shreyas-VJ/VoltView-EV-Demand-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd VoltView-EV-Demand-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

```bash
python download_dataset.py
```

### 7. Train the machine learning models

```bash
python -m src.train_model
```

### 8. Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

## 📚 Dataset

This project uses a publicly available EV charging transactions dataset.

**Dataset:** [A dataset for multi-faceted analysis of electric vehicle charging transactions](https://figshare.com/articles/dataset/A_dataset_for_multi-faceted_analysis_of_electric_vehicle_charging_transactions/22495141)

**Research Paper:** [Scientific Data – Dataset publication](https://doi.org/10.1038/s41597-024-02942-9)

The dataset represents charging transactions from a South Korean charging operator. Results should not automatically be generalized to other regions without further validation.

## 🔮 Future Enhancements

- Integration of real-time EV charging station data.
- More advanced time-series forecasting models.
- Weather and holiday information as additional prediction features.
- Deployment on a cloud platform.
- Support for datasets from multiple geographical regions.

## ⚠️ Project Scope

VoltView predicts hourly energy demand in kWh using historical transaction data. It does not currently provide live charger availability, queue predictions, or real-time station monitoring.

## 👨‍💻 Author

**Shreyas VJ**

- GitHub: [@Shreyas-VJ](https://github.com/Shreyas-VJ)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with Python, Machine Learning, and Streamlit.**