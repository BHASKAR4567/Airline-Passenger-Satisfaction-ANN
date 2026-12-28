# ✈️ Airline Passenger Satisfaction – ANN Prediction App

A Streamlit web app that uses an **Optuna-tuned Artificial Neural Network (ANN)** saved in a single **`model.pkl`** file to predict whether an airline passenger will be **Satisfied** or **Not Satisfied**.

## Problem
- **Type:** Binary classification
- **Target:** `Satisfaction` (`1` = Satisfied, `0` = Neutral or Dissatisfied)
- **Dataset:** 129,880 passenger records, 23 encoded input features after dropping `ID` and one-hot encoding categorical columns

## Training Workflow (`app.ipynb`)
1. EDA and data understanding
2. Stratified 80/20 train/test split **before** fitting imputation medians, outlier caps (1st/99th percentile), and `StandardScaler` (zero data leakage)
3. Start with a **random untrained ANN** and a **baseline trained ANN** (`[32, 16]`, ReLU)
4. Run **Optuna** hyperparameter tuning (12 trials over layers, units, activation, dropout, learning rate, and batch size)
5. Rebuild and train the **final best ANN** using Optuna's `best_params` with `EarlyStopping`
6. Save everything (model config, weights, scaler, feature column order, outlier bounds, medians, best params, and metrics) into a single **`model.pkl`**

### Results (Test Set: 25,976 passengers)
| Stage | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Random Untrained Model | 57.04% | 51.04% | 27.30% | 35.57% |
| Baseline Trained ANN (`[32, 16]`) | 95.16% | 96.36% | 92.35% | 94.31% |
| **Optuna Best Final ANN** (`[128, 64, 128]`, ReLU, dropout `0.1`, lr `0.00118`, bs `128`) | **96.30%** | **97.42%** | **93.97%** | **95.67%** |

Confusion Matrix: `TN=14,409`, `FP=281`, `FN=680`, `TP=10,606` (restored best epoch: 17/21)

## Project Structure
```
ann task file/
├── app.ipynb          # EDA, baseline ANN, Optuna tuning, saves single model.pkl
├── app.py             # Streamlit app (loads only model.pkl)
├── model.pkl          # Single model bundle (config, weights, scaler, columns, bounds, metrics)
├── requirements.txt
├── README.md
└── .venv/
```

## Run Locally
```bash
streamlit run app.py
```
