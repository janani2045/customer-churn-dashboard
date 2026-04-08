"""
Main pipeline script demonstrating the complete end-to-end workflow
for the customer churn prediction system.

This script shows how to use all modules together:
1. Data preprocessing
2. Feature engineering
3. Model training
4. Evaluation
5. Predictions
6. Recommendations
"""

import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator
from src.predict import ChurnPredictor
from src.recommend import RecommendationEngine, print_customer_report


def main():
    """
    Execute the complete churn prediction pipeline.
    """
    print("="*70)
    print("CUSTOMER CHURN PREDICTION SYSTEM - COMPLETE PIPELINE")
    print("="*70)
    
    # ==================== STEP 1: DATA PREPROCESSING ====================
    print("\n[STEP 1] Loading and preprocessing data...")
    data_path = 'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Please ensure the Telco Customer Churn dataset is placed in data/raw/")
        return
    
    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.preprocess()
    print(f"✓ Data preprocessed: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # ==================== STEP 2: FEATURE ENGINEERING ====================
    print("\n[STEP 2] Engineering features...")
    engineer = FeatureEngineer(df)
    df = engineer.engineer_features()
    print(f"✓ Features engineered: {df.shape[1]} total features")
    new_features = engineer.get_new_features()
    print(f"  New features created: {new_features}")
    
    # ==================== STEP 3: MODEL TRAINING ====================
    print("\n[STEP 3] Training XGBoost model...")
    os.makedirs('models', exist_ok=True)
    
    trainer = ModelTrainer(df, target_col='Churn')
    trainer.prepare_data()
    trainer.train_model(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8
    )
    trainer.save_model()
    print("✓ Model trained and saved")
    print(f"  Training set size: {trainer.X_train.shape}")
    print(f"  Test set size: {trainer.X_test.shape}")
    
    # ==================== STEP 4: MODEL EVALUATION ====================
    print("\n[STEP 4] Evaluating model performance...")
    evaluator = ModelEvaluator()
    evaluator.evaluate(trainer.X_test, trainer.y_test)
    evaluator.print_full_report()
    evaluator.print_feature_importance(trainer.get_feature_names(), top_n=10)
    
    # ==================== STEP 5: MAKING PREDICTIONS ====================
    print("\n[STEP 5] Making predictions on new customers...")
    predictor = ChurnPredictor()
    
    # Get predictions for test set
    test_df = df.iloc[trainer.X_test.shape[0]:]  # This is for demo purposes
    predictions = predictor.predict_with_confidence(test_df[trainer.get_feature_names()])
    print(f"✓ Predictions made for {len(predictions)} customers")
    print(f"  Predicted churn rate: {predictions['churn_prediction'].mean():.2%}")
    
    # ==================== STEP 6: BUSINESS RECOMMENDATIONS ====================
    print("\n[STEP 6] Generating retention recommendations...")
    
    # Get high-risk customer
    high_risk_idx = predictions['churn_prob'].idxmax()
    customer_data = df.iloc[high_risk_idx].to_dict()
    churn_prob = predictions.loc[high_risk_idx, 'churn_prob']
    churn_pred = predictions.loc[high_risk_idx, 'churn_prediction']
    
    engine = RecommendationEngine()
    report = engine.generate_customer_report(
        high_risk_idx, customer_data, churn_prob, bool(churn_pred)
    )
    
    print("✓ Recommendations generated for high-risk customer:")
    print_customer_report(report)
    
    print("="*70)
    print("PIPELINE EXECUTION COMPLETE")
    print("="*70)
    print("\nNext steps:")
    print("1. Review model performance in evaluate.py output")
    print("2. Deploy the trained model for real-time predictions")
    print("3. Use recommend.py to generate retention strategies")
    print("4. Monitor model performance with new data over time")


if __name__ == "__main__":
    main()
