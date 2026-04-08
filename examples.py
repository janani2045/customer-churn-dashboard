"""
Quick example showing how to use individual modules
"""

# Example 1: Preprocessing only
# =============================
# from src.preprocessing import preprocess_pipeline
# df, encoders = preprocess_pipeline('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')


# Example 2: Feature Engineering only
# =====================================
# from src.feature_engineering import engineer_features_pipeline
# df = engineer_features_pipeline(df)


# Example 3: Training a new model
# ================================
# from src.train import train_pipeline
# model, feature_names, scaler = train_pipeline(df, model_dir='models')


# Example 4: Making predictions on new data
# ==========================================
# from src.predict import make_predictions
# import pandas as pd
# new_customers = pd.read_csv('new_customers.csv')
# predictions = make_predictions(new_customers)
# print(predictions)


# Example 5: Getting recommendations for a single customer
# =========================================================
# from src.recommend import RecommendationEngine, print_customer_report
# engine = RecommendationEngine()
# customer_data = {'tenure': 24, 'MonthlyCharges': 85.5, 'CLV': 2000, ...}
# report = engine.generate_customer_report(1, customer_data, 0.75, True)
# print_customer_report(report)


# Example 6: Batch evaluation and recommendations
# ================================================
# from src.predict import make_predictions
# from src.recommend import get_batch_recommendations, print_batch_recommendations
# import pandas as pd
#
# customers = pd.read_csv('customer_data.csv')
# predictions = make_predictions(customers)
# recommendations = get_batch_recommendations(predictions, customers)
# print_batch_recommendations(recommendations, top_n=20)


print("This is an example module showing how to use the churn prediction system.")
print("See the comments above for usage examples of each module.")
