# EV Charging Station Demand Prediction — VoltView

A web-based machine-learning project that estimates **hourly EV charging energy demand (kWh)** from historical charging-session data.

The application includes:
- A premium VoltView Streamlit dashboard
- Dataset download and preprocessing pipeline
- Three regression models: Linear Regression, Random Forest, and Gradient Boosting
- Model comparison using MAE, RMSE, and R²
- Hourly demand prediction interface
- Dataset exploration and CSV export
- Additional high-demand classification evaluation: confusion matrix, accuracy, precision, recall, specificity, F1 score, ROC curve, and ROC-AUC

## Project structure

```text
EV-Charging-Station-Demand/
├── dashboard/
│   └── app.py
├── dataset/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
├── download_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements

- Python 3.10 or newer (use a Python version supported by the installed scikit-learn release)
- Internet connection for the initial public dataset download
- VS Code or another Python editor (optional)

## Windows setup (Command Prompt)

Open Command Prompt in the `EV-Charging-Station-Demand` folder.

Create a virtual environment:

```cmd
py -m venv .venv
```

Activate it:

```cmd
.venv\Scripts\activate.bat
```

Install dependencies:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the dataset:

```cmd
python download_dataset.py
```

Train and evaluate the models:

```cmd
python -m src.train_model
```

Start the dashboard:

```cmd
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## If your virtual environment is in the parent folder

If `.venv` was created one folder above this project, activate it from this folder using:

```cmd
..\.venv\Scripts\activate.bat
```

## Evaluation methodology

The primary prediction task is **regression**: predict energy demand in kWh for a charger-hour. The regression models are compared using:
- MAE — Mean Absolute Error
- RMSE — Root Mean Squared Error
- R² — coefficient of determination

The dashboard also reports binary classification metrics for a derived **high-demand detection** view:
- A charger-hour is labelled high demand when its actual demand is at or above the 75th percentile of the training target.
- The percentile threshold is calculated from training data only.
- The regression model's predicted kWh is used as a continuous score for ROC/AUC and thresholded at the same training-derived cutoff for the confusion matrix.
- Accuracy, precision, recall/sensitivity, specificity, F1 score, ROC curve, and ROC-AUC are calculated on the chronological test set.

These are secondary threshold-based metrics derived from the regression model. They do not mean that a separate classification model is being trained.

## Dataset note

The downloader retrieves the public EV charging transactions dataset referenced in the project script. The dataset reflects its original operator, region, and collection period; results should not be presented as a universal representation of every charging network.

## Troubleshooting

- If `No module named streamlit` appears, activate `.venv` and run `pip install -r requirements.txt`.
- If the dashboard says the model/data are missing, run `python download_dataset.py` and then `python -m src.train_model`.
- Keep the terminal running while the Streamlit dashboard is open. Stop it with `Ctrl + C`.
