import pandas as pd
import numpy as np
import joblib
from utils import load_config

class ChurnPredictor:
    def __init__(self):
        self.config = load_config()
        self.model = None
        self.preprocessor = None
        self.load_model()
    
    def load_model(self):
        """Load trained model and preprocessor"""
        try:
            self.model = joblib.load(self.config['model']['model_path'])
            self.preprocessor = joblib.load(self.config['model']['preprocessor_path'])
            print("Model and preprocessor loaded successfully!")
        except FileNotFoundError:
            print("Model files not found! Please train the model first.")
    
    def preprocess_new_data(self, data):
        """Preprocess new data using saved preprocessor"""
        # Create a copy to avoid modifying original data
        processed_data = data.copy()
        
        # Handle missing values
        numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
        
        if 'customerID' in categorical_cols:
            categorical_cols.remove('customerID')
        
        # Apply preprocessing
        if numerical_cols:
            processed_data[numerical_cols] = self.preprocessor['imputer_num'].transform(processed_data[numerical_cols])
        
        if categorical_cols:
            processed_data[categorical_cols] = self.preprocessor['imputer_cat'].transform(processed_data[categorical_cols])
        
        # Encode categorical variables
        for col, encoder in self.preprocessor['label_encoders'].items():
            if col in processed_data.columns:
                processed_data[col] = encoder.transform(processed_data[col].astype(str))
        
        # Scale numerical features
        if numerical_cols:
            processed_data[numerical_cols] = self.preprocessor['scaler'].transform(processed_data[numerical_cols])
        
        return processed_data
    
    def predict_churn(self, customer_data):
        """Predict churn probability for a single customer"""
        if self.model is None:
            return {"error": "Model not loaded"}
        
        # Preprocess the data
        processed_data = self.preprocess_new_data(customer_data)
        
        # Remove customerID if present
        if 'customerID' in processed_data.columns:
            processed_data = processed_data.drop('customerID', axis=1)
        
        # Make prediction
        churn_probability = self.model.predict_proba(processed_data)[0][1]
        churn_prediction = self.model.predict(processed_data)[0]
        
        return {
            'churn_probability': float(churn_probability),
            'churn_prediction': bool(churn_prediction),
            'churn_status': 'High Risk' if churn_probability > 0.5 else 'Low Risk'
        }
    
    def batch_predict(self, customer_data_batch):
        """Predict churn for multiple customers"""
        if self.model is None:
            return {"error": "Model not loaded"}
        
        # Preprocess the data
        processed_data = self.preprocess_new_data(customer_data_batch)
        
        # Store customerIDs if present
        customer_ids = None
        if 'customerID' in processed_data.columns:
            customer_ids = processed_data['customerID'].values
            processed_data = processed_data.drop('customerID', axis=1)
        
        # Make predictions
        churn_probabilities = self.model.predict_proba(processed_data)[:, 1]
        churn_predictions = self.model.predict(processed_data)
        
        # Create results
        results = []
        for i, (prob, pred) in enumerate(zip(churn_probabilities, churn_predictions)):
            result = {
                'churn_probability': float(prob),
                'churn_prediction': bool(pred),
                'churn_status': 'High Risk' if prob > 0.5 else 'Low Risk'
            }
            if customer_ids is not None:
                result['customerID'] = customer_ids[i]
            results.append(result)
        
        return results

def test_prediction():
    """Test the prediction with sample data"""
    predictor = ChurnPredictor()
    
    # Sample customer data for testing
    sample_data = pd.DataFrame({
        'customerID': ['TEST_001'],
        'gender': ['Female'],
        'SeniorCitizen': [0],
        'Partner': ['Yes'],
        'Dependents': ['No'],
        'tenure': [12],
        'PhoneService': ['Yes'],
        'MultipleLines': ['No'],
        'InternetService': ['Fiber optic'],
        'OnlineSecurity': ['No'],
        'OnlineBackup': ['No'],
        'DeviceProtection': ['No'],
        'TechSupport': ['No'],
        'StreamingTV': ['Yes'],
        'StreamingMovies': ['Yes'],
        'Contract': ['Month-to-month'],
        'PaperlessBilling': ['Yes'],
        'PaymentMethod': ['Electronic check'],
        'MonthlyCharges': [85.0],
        'TotalCharges': [1020.0]
    })
    
    result = predictor.predict_churn(sample_data)
    print("Sample Prediction Result:")
    print(result)

if __name__ == "__main__":
    test_prediction()