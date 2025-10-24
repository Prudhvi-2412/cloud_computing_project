import joblib
import pandas as pd

# Load the model and check its features
model = joblib.load('models/random_forest_churn_model.pkl')
train_data = pd.read_csv('data/processed/train_data.csv')

print("=== MODEL FEATURE CHECK ===")
print(f"Model feature names: {model.feature_names_in_}")
print(f"Training data columns: {train_data.columns.tolist()}")
print(f"Training data features (excluding Churn): {train_data.drop('Churn', axis=1).columns.tolist()}")

# Check if they match
expected_features = train_data.drop('Churn', axis=1).columns.tolist()
actual_features = model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else "Not available"

print(f"\nExpected features: {expected_features}")
print(f"Actual model features: {actual_features}")
print(f"Match: {expected_features == actual_features}")