import pandas as pd
import joblib

print("=== DEBUGGING TRAINING DATA ===")

# Load the processed data
train_data = pd.read_csv('data/processed/train_data.csv')
test_data = pd.read_csv('data/processed/test_data.csv')

print("Training data columns:", train_data.columns.tolist())
print("Training data shape:", train_data.shape)
print("\nFirst 3 rows of training data:")
print(train_data.head(3))

# Check if Churn is in features during training
X_train = train_data.drop('Churn', axis=1)
print(f"\nFeatures used for training: {X_train.columns.tolist()}")
print(f"Number of features: {len(X_train.columns)}")

# Load the model and check its features
try:
    model = joblib.load('models/random_forest_churn_model.pkl')
    if hasattr(model, 'feature_names_in_'):
        print(f"\nModel was trained with features: {model.feature_names_in_.tolist()}")
        print(f"Number of features in model: {len(model.feature_names_in_)}")
        
        # Compare
        missing_in_model = set(X_train.columns) - set(model.feature_names_in_)
        extra_in_model = set(model.feature_names_in_) - set(X_train.columns)
        
        print(f"\nMissing in model: {missing_in_model}")
        print(f"Extra in model: {extra_in_model}")
    else:
        print("\nModel doesn't have feature_names_in_ attribute")
except Exception as e:
    print(f"Error loading model: {e}")