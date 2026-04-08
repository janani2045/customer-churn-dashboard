"""
Model evaluation module for customer churn prediction.
Evaluates model performance and generates classification reports.
"""

import logging
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates the performance of the churn prediction model."""
    
    def __init__(self, model_path='models/model.pkl', scaler_path='models/scaler.pkl'):
        """
        Initialize the evaluator with model and scaler.
        
        Args:
            model_path (str): Path to trained model
            scaler_path (str): Path to scaler
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.y_true = None
        self.y_pred = None
        self.y_proba = None
        self.metrics = {}
        
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test (np.ndarray or pd.DataFrame): Test features
            y_test (np.ndarray or pd.Series): Test labels
        """
        # Scale features if needed
        if isinstance(X_test, pd.DataFrame):
            X_test = self.scaler.transform(X_test)
        
        # Make predictions
        self.y_true = y_test
        self.y_pred = self.model.predict(X_test)
        self.y_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(self.y_true, self.y_pred),
            'precision': precision_score(self.y_true, self.y_pred),
            'recall': recall_score(self.y_true, self.y_pred),
            'f1': f1_score(self.y_true, self.y_pred),
            'roc_auc': roc_auc_score(self.y_true, self.y_proba)
        }
        
        logger.info("Model evaluation complete")
    
    def print_metrics(self):
        """Print all evaluation metrics."""
        if not self.metrics:
            raise ValueError("Model not evaluated. Call evaluate() first.")
        
        print("\n" + "="*50)
        print("MODEL PERFORMANCE METRICS")
        print("="*50)
        print(f"Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall:    {self.metrics['recall']:.4f}")
        print(f"F1-Score:  {self.metrics['f1']:.4f}")
        print(f"ROC-AUC:   {self.metrics['roc_auc']:.4f}")
        print("="*50 + "\n")
    
    def print_classification_report(self):
        """Print detailed classification report."""
        if self.y_pred is None:
            raise ValueError("Model not evaluated. Call evaluate() first.")
        
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        print(classification_report(self.y_true, self.y_pred, 
                                   target_names=['No Churn', 'Churn']))
        print("="*50 + "\n")
    
    def print_confusion_matrix(self):
        """Print confusion matrix."""
        if self.y_pred is None:
            raise ValueError("Model not evaluated. Call evaluate() first.")
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        print("\n" + "="*50)
        print("CONFUSION MATRIX")
        print("="*50)
        print(f"True Negatives:  {cm[0, 0]}")
        print(f"False Positives: {cm[0, 1]}")
        print(f"False Negatives: {cm[1, 0]}")
        print(f"True Positives:  {cm[1, 1]}")
        print("="*50 + "\n")
    
    def print_full_report(self):
        """Print a comprehensive evaluation report."""
        self.print_metrics()
        self.print_classification_report()
        self.print_confusion_matrix()
    
    def get_metrics(self):
        """
        Get evaluation metrics as a dictionary.
        
        Returns:
            dict: Performance metrics
        """
        return self.metrics
    
    def get_feature_importance(self, feature_names=None, top_n=10):
        """
        Get feature importance from the model.
        
        Args:
            feature_names (list): Names of features
            top_n (int): Number of top features to return
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        importance = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importance))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def print_feature_importance(self, feature_names=None, top_n=10):
        """
        Print top features by importance.
        
        Args:
            feature_names (list): Names of features
            top_n (int): Number of top features to print
        """
        importance_df = self.get_feature_importance(feature_names, top_n)
        
        print("\n" + "="*50)
        print(f"TOP {top_n} FEATURE IMPORTANCE")
        print("="*50)
        print(importance_df.to_string(index=False))
        print("="*50 + "\n")


def evaluate_model(X_test, y_test, model_path='models/model.pkl', 
                   scaler_path='models/scaler.pkl', feature_names=None):
    """
    Convenience function to evaluate the trained model.
    
    Args:
        X_test (np.ndarray or pd.DataFrame): Test features
        y_test (np.ndarray or pd.Series): Test labels
        model_path (str): Path to trained model
        scaler_path (str): Path to scaler
        feature_names (list): Feature names for importance analysis
    """
    evaluator = ModelEvaluator(model_path, scaler_path)
    evaluator.evaluate(X_test, y_test)
    evaluator.print_full_report()
    
    if feature_names:
        evaluator.print_feature_importance(feature_names)
