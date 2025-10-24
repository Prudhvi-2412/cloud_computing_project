import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import os

def load_config():
    """Load configuration from YAML file"""
    with open('config.yaml', 'r') as file:
        return yaml.safe_load(file)

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/raw',
        'data/processed', 
        'data/external',
        'models',
        'notebooks',
        'tests',
        'app/templates'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def save_processed_data(X_train, X_test, y_train, y_test, config):
    """Save processed train and test data"""
    # Convert back to DataFrames and add column names
    feature_columns = X_train.columns.tolist()
    
    # Create DataFrames with proper column names
    train_df = pd.DataFrame(X_train, columns=feature_columns)
    train_df['Churn'] = y_train.values if hasattr(y_train, 'values') else y_train
    
    test_df = pd.DataFrame(X_test, columns=feature_columns)
    test_df['Churn'] = y_test.values if hasattr(y_test, 'values') else y_test
    
    # Save to CSV
    train_df.to_csv(config['data']['train_data'], index=False)
    test_df.to_csv(config['data']['test_data'], index=False)
    
    print("Processed data saved successfully!")
    print(f"Training data shape: {train_df.shape}")
    print(f"Testing data shape: {test_df.shape}")