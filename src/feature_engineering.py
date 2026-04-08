"""
Feature engineering module for customer churn prediction.
Creates new features like Customer Lifetime Value (CLV) and engagement scores.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates and transforms features for the churn prediction model."""
    
    def __init__(self, df):
        """
        Initialize the feature engineer with a dataframe.
        
        Args:
            df (pd.DataFrame): Preprocessed dataframe
        """
        self.df = df.copy()
        self.original_cols = list(df.columns)
        
    def create_clv(self):
        """
        Create Customer Lifetime Value (CLV) feature.
        CLV = Monthly Charges * Contract Length (approximated by tenure)
        
        Returns:
            pd.DataFrame: Dataframe with CLV feature
        """
        if 'MonthlyCharges' not in self.df.columns or 'tenure' not in self.df.columns:
            logger.warning("MonthlyCharges or tenure not in dataframe. Skipping CLV creation.")
            return self.df
        
        # CLV = Monthly charge × estimated contract length (using tenure as proxy)
        self.df['CLV'] = self.df['MonthlyCharges'] * (self.df['tenure'] / 12 + 1)
        logger.info("Created CLV feature")
        return self.df
    
    def create_engagement_score(self):
        """
        Create engagement score based on services used.
        Score increases with more services subscribed.
        
        Returns:
            pd.DataFrame: Dataframe with engagement score
        """
        # Services columns (adjust based on actual dataset)
        service_cols = [
            'PhoneService', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies'
        ]
        
        # Count how many services each customer has
        available_services = [col for col in service_cols if col in self.df.columns]
        
        if available_services:
            self.df['EngagementScore'] = (self.df[available_services] > 0).sum(axis=1)
            logger.info(f"Created EngagementScore based on {len(available_services)} services")
        else:
            logger.warning("No service columns found. Creating dummy engagement score.")
            self.df['EngagementScore'] = 0
        
        return self.df
    
    def create_charge_increase_ratio(self):
        """
        Create feature for charge increase over time.
        Ratio = Total Charges / (Monthly Charges * Tenure)
        High ratio may indicate usage growth or contract changes.
        
        Returns:
            pd.DataFrame: Dataframe with charge increase ratio
        """
        if 'TotalCharges' not in self.df.columns or 'MonthlyCharges' not in self.df.columns:
            logger.warning("Required charge columns not found. Skipping charge ratio.")
            return self.df
        
        # Avoid division by zero
        monthly_total = self.df['MonthlyCharges'] * (self.df['tenure'] + 1)
        monthly_total = monthly_total.replace(0, 1)  # Replace zeros
        
        self.df['ChargeIncreaseRatio'] = self.df['TotalCharges'] / monthly_total
        logger.info("Created ChargeIncreaseRatio feature")
        return self.df
    
    def create_tenure_categories(self):
        """
        Create categorical tenure groups (New, Regular, Loyal).
        
        Returns:
            pd.DataFrame: Dataframe with tenure categories
        """
        if 'tenure' not in self.df.columns:
            logger.warning("tenure column not found. Skipping tenure categories.")
            return self.df
        
        def categorize_tenure(tenure):
            if tenure < 12:
                return 0  # New
            elif tenure < 48:
                return 1  # Regular
            else:
                return 2  # Loyal
        
        self.df['TenureCategory'] = self.df['tenure'].apply(categorize_tenure)
        logger.info("Created TenureCategory feature")
        return self.df
    
    def get_new_features(self):
        """
        Get list of newly created features.
        
        Returns:
            list: Names of new features
        """
        new_cols = [col for col in self.df.columns if col not in self.original_cols]
        return new_cols
    
    def engineer_features(self):
        """
        Execute the complete feature engineering pipeline.
        
        Returns:
            pd.DataFrame: Dataframe with engineered features
        """
        self.create_clv()
        self.create_engagement_score()
        self.create_charge_increase_ratio()
        self.create_tenure_categories()
        
        new_features = self.get_new_features()
        logger.info(f"Feature engineering complete. Created {len(new_features)} new features: {new_features}")
        return self.df


def engineer_features_pipeline(df):
    """
    Convenience function to run the complete feature engineering pipeline.
    
    Args:
        df (pd.DataFrame): Preprocessed dataframe
        
    Returns:
        pd.DataFrame: Dataframe with engineered features
    """
    engineer = FeatureEngineer(df)
    return engineer.engineer_features()
