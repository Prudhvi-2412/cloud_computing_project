import pandas as pd
import numpy as np
import joblib
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=== SIMPLE MODEL TRAINING ===")

# Load config
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Load processed data
print("Loading processed data...")
train_data = pd.read_csv('data/processed/train_data.csv')
test_data = pd.read_csv('data/processed/test_data.csv')

# Separate features and target
X_train = train_data.drop('Churn', axis=1)
y_train = train_data['Churn']
X_test = test_data.drop('Churn', axis=1)
y_test = test_data['Churn']

print(f"Training data: {X_train.shape}")
print(f"Testing data: {X_test.shape}")

# Train Random Forest
print("\n=== TRAINING RANDOM FOREST ===")
rf_params = config['random_forest']

model = RandomForestClassifier(
    n_estimators=rf_params['n_estimators'],
    max_depth=rf_params['max_depth'],
    min_samples_split=rf_params['min_samples_split'],
    min_samples_leaf=rf_params['min_samples_leaf'],
    random_state=rf_params['random_state'],
    n_jobs=-1
)

model.fit(X_train, y_train)
print("Model trained successfully!")

# Evaluate
print("\n=== MODEL EVALUATION ===")
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"AUC Score: {auc_score:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Churn', 'Churn']))

# Feature importance
importance = model.feature_importances_
feature_imp_df = pd.DataFrame({
    'feature': X_train.columns.tolist(),
    'importance': importance
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_imp_df.head(10))

# Save model
model_path = config['model']['model_path']
joblib.dump(model, model_path)
print(f"\n✅ Model saved to: {model_path}")

# Verify
if os.path.exists(model_path):
    file_size = os.path.getsize(model_path)
    print(f"✅ Model file verified! Size: {file_size} bytes")
else:
    print("❌ ERROR: Model file was not created!")

print("\n🎉 MODEL TRAINING COMPLETED!")