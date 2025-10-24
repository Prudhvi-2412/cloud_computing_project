import pandas as pd
import numpy as np
import joblib
import yaml
import sys
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Add the parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_config():
    """Load configuration from YAML file"""
    with open('config.yaml', 'r') as file:
        return yaml.safe_load(file)

class ModelTrainer:
    def __init__(self):
        self.config = load_config()
        self.model = None
        
    def load_processed_data(self):
        """Load processed training and testing data"""
        try:
            train_data = pd.read_csv(self.config['data']['train_data'])
            test_data = pd.read_csv(self.config['data']['test_data'])
            
            # Separate features and target
            X_train = train_data.drop('Churn', axis=1)
            y_train = train_data['Churn']
            X_test = test_data.drop('Churn', axis=1)
            y_test = test_data['Churn']
            
            print(f"Training data loaded: {X_train.shape}")
            print(f"Testing data loaded: {X_test.shape}")
            
            return X_train, X_test, y_train, y_test
            
        except FileNotFoundError as e:
            print(f"Processed data not found! Error: {e}")
            print("Please run preprocessing first.")
            return None, None, None, None
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("\n=== TRAINING RANDOM FOREST MODEL ===")
        
        # Get Random Forest parameters from config
        rf_params = self.config['random_forest']
        
        # Initialize Random Forest model
        self.model = RandomForestClassifier(
            n_estimators=rf_params['n_estimators'],
            max_depth=rf_params['max_depth'],
            min_samples_split=rf_params['min_samples_split'],
            min_samples_leaf=rf_params['min_samples_leaf'],
            random_state=rf_params['random_state'],
            n_jobs=-1  # Use all available cores
        )
        
        # Train the model
        self.model.fit(X_train, y_train)
        print("Random Forest model trained successfully!")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n=== MODEL EVALUATION ===")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Not Churn', 'Churn']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        return accuracy, auc_score, y_pred, y_pred_proba
    
    def plot_feature_importance(self, feature_names):
        """Plot feature importance"""
        print("\n=== FEATURE IMPORTANCE ===")
        
        importance = self.model.feature_importances_
        feature_imp_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("Top 10 Most Important Features:")
        print(feature_imp_df.head(10))
        
        # Plot feature importance
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_imp_df.head(15), x='importance', y='feature')
        plt.title('Top 15 Feature Importance - Random Forest')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('models/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return feature_imp_df
    
    def save_model(self):
        """Save trained model"""
        if self.model is not None:
            model_path = self.config['model']['model_path']
            joblib.dump(self.model, model_path)
            print(f"\nModel saved to: {model_path}")
            
            # Verify the file was created
            if os.path.exists(model_path):
                file_size = os.path.getsize(model_path)
                print(f"Model file created successfully! Size: {file_size} bytes")
            else:
                print("❌ ERROR: Model file was not created!")
        else:
            print("No model to save!")
    
    def run_training_pipeline(self):
        """Run complete training pipeline"""
        print("STARTING MODEL TRAINING PIPELINE")
        
        # Load processed data
        X_train, X_test, y_train, y_test = self.load_processed_data()
        
        if X_train is None:
            print("❌ Cannot proceed without processed data!")
            return None
        
        # Train Random Forest model
        model = self.train_random_forest(X_train, y_train)
        
        # Evaluate model
        accuracy, auc_score, y_pred, y_pred_proba = self.evaluate_model(X_test, y_test)
        
        # Plot feature importance
        feature_imp_df = self.plot_feature_importance(X_train.columns.tolist())
        
        # Save model
        self.save_model()
        
        print("\n=== MODEL TRAINING COMPLETED SUCCESSFULLY! ===")
        
        return {
            'model': model,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'feature_importance': feature_imp_df,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }

if __name__ == "__main__":
    trainer = ModelTrainer()
    results = trainer.run_training_pipeline()