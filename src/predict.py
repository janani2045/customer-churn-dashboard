import pandas as pd
import joblib


def load_model():
    model = joblib.load("model.pkl")
    columns = joblib.load("columns.pkl")
    return model, columns


def predict_churn(input_dict):
    model, columns = load_model()

    # Convert input to DataFrame
    df = pd.DataFrame([input_dict])

    # Match training structure
    df = df.reindex(columns=columns, fill_value=0)

    # Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return prediction, probability