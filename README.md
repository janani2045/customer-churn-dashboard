# Customer Churn Prediction System

A complete, modular Python project for predicting and managing customer churn with business recommendations.

## 📋 Project Overview

This system provides an industry-standard, beginner-friendly solution for:
- **Data Preprocessing**: Load, clean, and encode customer data
- **Feature Engineering**: Create meaningful features like Customer Lifetime Value (CLV) and engagement scores
- **Model Training**: Train an XGBoost classifier with scikit-learn
- **Predictions**: Make real-time churn predictions with confidence scores
- **Evaluation**: Comprehensive model performance analysis
- **Recommendations**: Generate actionable business strategies for at-risk customers

## 🗂️ Project Structure

```
churn-project/
├── src/                          # Core modules
│   ├── __init__.py              # Package initialization
│   ├── preprocessing.py         # Data loading and cleaning
│   ├── feature_engineering.py   # Feature creation and transformation
│   ├── train.py                 # Model training and saving
│   ├── predict.py               # Making predictions
│   ├── evaluate.py              # Model evaluation and metrics
│   └── recommend.py             # Business recommendations
├── notebooks/                    # Jupyter notebooks for EDA
│   ├── 01_EDA.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_explainability.ipynb
├── app/                          # Streamlit web application
│   └── streamlit_app.py
├── data/                         # Data directory
│   ├── raw/                      # Original dataset
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/                # Cleaned data
│       └── cleaned_data.csv
├── models/                       # Saved models (generated)
│   ├── model.pkl                # Trained XGBoost model
│   ├── columns.pkl              # Feature column names
│   └── scaler.pkl               # StandardScaler for feature scaling
├── main.py                       # Complete pipeline script
├── examples.py                   # Usage examples
├── requirements.txt              # Python dependencies
├── config.yaml                   # Configuration file
└── README.md                     # This file
```

