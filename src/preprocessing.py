"""
Data preprocessing module for customer churn prediction.
Handles data loading, cleaning, and basic transformations.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses customer churn data."""
    
    def __init__(self, filepath):
        """
        Initialize the preprocessor with a data file path.
        
        Args:
            filepath (str): Path to the raw data CSV file
        """
        self.filepath = filepath
        self.df = None
        self.label_encoders = {}
        
    def load_data(self):
        """
        Load data from CSV file.
        
        Returns:
            pd.DataFrame: Loaded dataframe
        """
        try:
            self.df = pd.read_csv(self.filepath)
            logger.info(f"Data loaded successfully. Shape: {self.df.shape}")
            return self.df
        except FileNotFoundError:
            logger.error(f"File not found at {self.filepath}")
            raise
    
    def clean_data(self):
        """
        Clean the dataset by handling missing values and data type conversions.
        
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Remove leading/trailing spaces from object columns
        for col in self.df.select_dtypes(include=['object']).columns:
            self.df[col] = self.df[col].str.strip()
        
        # Handle missing values
        missing_count = self.df.isnull().sum().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing values. Dropping rows with NaN.")
            self.df = self.df.dropna()
        
        # Remove duplicates
        duplicate_count = self.df.duplicated().sum()
        if duplicate_count > 0:
            logger.info(f"Found {duplicate_count} duplicates. Removing them.")
            self.df = self.df.drop_duplicates()
        
        # Convert numeric columns stored as strings
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
        self.df = self.df.dropna()
        
        logger.info(f"Data cleaned. New shape: {self.df.shape}")
        return self.df
    
    def encode_categorical(self):
        """
        Encode categorical variables using LabelEncoder.
        
        Returns:
            pd.DataFrame: Dataframe with encoded categorical variables
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
        
        logger.info(f"Encoded {len(categorical_cols)} categorical columns")
        return self.df
    
    def preprocess(self):
        """
        Execute the complete preprocessing pipeline.
        
        Returns:
            pd.DataFrame: Fully preprocessed dataframe
        """
        self.load_data()
        self.clean_data()
        self.encode_categorical()
        logger.info("Preprocessing complete")
        return self.df
    
    def get_label_encoders(self):
        """Get the fitted label encoders for later use."""
        return self.label_encoders


def preprocess_pipeline(filepath):
    """
    Convenience function to run the complete preprocessing pipeline.
    
    Args:
        filepath (str): Path to raw data CSV
        
    Returns:
        tuple: (preprocessed dataframe, label encoders dict)
    """
    preprocessor = DataPreprocessor(filepath)
    df = preprocessor.preprocess()
    encoders = preprocessor.get_label_encoders()
    return df, encoders
