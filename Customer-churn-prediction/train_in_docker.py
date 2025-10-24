import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import sys

def main():
    print("=== TRAINING MODEL INSIDE DOCKER ===")
    
    # Add the src directory to path
    sys.path.append('/app/src')
    
    try:
        # Load processed data
        train_data = pd.read_csv('data/processed/train_data.csv')
        test_data = pd.read_csv('data/processed/test_data.csv')
        
        print(f"Training data shape: {train_data.shape}")
        print(f"Test data shape: {test_data.shape}")
        
        # Separate features and target
        X_train = train_data.drop('Churn', axis=1)
        y_train = train_data['Churn']
        X_test = test_data.drop('Churn', axis=1)
        y_test = test_data['Churn']
        
        print(f"Features: {X_train.columns.tolist()}")
        print(f"Number of features: {len(X_train.columns)}")
        
        # Train Random Forest model
        print("\nTraining Random Forest model...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        print("Model trained successfully!")
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nModel Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Save the model
        model_path = 'models/random_forest_churn_model.pkl'
        joblib.dump(model, model_path)
        
        print(f"\n✅ Model saved to: {model_path}")
        
        # Verify
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            print(f"✅ Model file created! Size: {file_size} bytes")
            return True
        else:
            print("❌ ERROR: Model file was not created!")
            return False
            
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)