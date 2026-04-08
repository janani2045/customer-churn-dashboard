"""
Model training module for customer churn prediction.
Trains an XGBoost classifier and saves the model along with feature columns.
"""

import pandas as pd
import joblib
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trains and saves the churn prediction model."""
    
    def __init__(self, df, target_col='Churn'):
        """
        Initialize the model trainer.
        
        Args:
            df (pd.DataFrame): Engineered feature dataframe
            target_col (str): Name of target column
        """
        self.df = df
        self.target_col = target_col
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def prepare_data(self, test_size=0.2, random_state=42):
        """
        Prepare data for training by splitting and scaling.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        # Separate features and target
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        
        self.feature_names = list(X.columns)
        
        # Split into train and test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        logger.info(f"Data prepared. Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")
    
    def train_model(self, **xgb_params):
        """
        Train XGBoost classifier.
        
        Args:
            **xgb_params: XGBoost hyperparameters
        """
        if self.X_train is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        # Default parameters (can be overridden)
        default_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'use_label_encoder': False,
            'eval_metric': 'logloss'
        }
        
        # Merge with provided parameters
        default_params.update(xgb_params)
        
        self.model = XGBClassifier(**default_params)
        self.model.fit(self.X_train, self.y_train)
        
        logger.info("Model training complete")
    
    def save_model(self, model_path='models/model.pkl', columns_path='models/columns.pkl',
                   scaler_path='models/scaler.pkl'):
        """
        Save trained model, feature columns, and scaler to disk.
        
        Args:
            model_path (str): Path to save the model
            columns_path (str): Path to save feature columns
            scaler_path (str): Path to save the scaler
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        # Create models directory if needed
        import os
        os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.feature_names, columns_path)
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Columns saved to {columns_path}")
        logger.info(f"Scaler saved to {scaler_path}")
    
    def get_model(self):
        """Get the trained model."""
        return self.model
    
    def get_feature_names(self):
        """Get the feature names used during training."""
        return self.feature_names


def train_pipeline(df, target_col='Churn', model_dir='models'):
    """
    Convenience function to run the complete training pipeline.
    
    Args:
        df (pd.DataFrame): Engineered feature dataframe
        target_col (str): Name of target column
        model_dir (str): Directory to save models
        
    Returns:
        tuple: (trained model, feature names, scaler)
    """
    trainer = ModelTrainer(df, target_col)
    trainer.prepare_data()
    trainer.train_model()
    trainer.save_model(
        model_path=f'{model_dir}/model.pkl',
        columns_path=f'{model_dir}/columns.pkl',
        scaler_path=f'{model_dir}/scaler.pkl'
    )
    
    return trainer.get_model(), trainer.get_feature_names(), trainer.scaler
