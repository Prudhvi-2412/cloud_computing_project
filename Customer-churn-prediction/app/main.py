from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import boto3
import json
import os
import sys
from decimal import Decimal

# Initialize logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

# Add this import for A/B testing
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.model_ab_testing import ABTestingManager

app = Flask(__name__)

# Configuration
CHURN_THRESHOLD = 0.45
HIGH_RISK_THRESHOLD = 0.7
LOW_RISK_THRESHOLD = 0.3

# Global variables
model = None
preprocessor = None
s3_client = None
dynamodb = None
model_table = None
prediction_table = None

# Add global A/B testing manager
ab_manager = None

def load_model():
    """Load the trained model and preprocessor"""
    global model, preprocessor, s3_client, dynamodb, model_table, prediction_table, ab_manager
    try:
        # Load model and preprocessor
        model = joblib.load('models/random_forest_churn_model.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        
        # Initialize AWS clients
        try:
            s3_client = boto3.client('s3', region_name='ap-south-1')
            dynamodb = boto3.resource('dynamodb', region_name='ap-south-1')
            model_table = dynamodb.Table('churn-model-registry')
            prediction_table = dynamodb.Table('churn-prediction-logs')
            # Initialize A/B testing manager
            ab_manager = ABTestingManager()
            logger.info("AWS services initialized successfully!")
        except Exception as aws_error:
            logger.warning(f"AWS services not available: {str(aws_error)}")
            print(f"AWS services not available: {str(aws_error)}")
        
        logger.info("✅ Model and preprocessor loaded successfully!")
        print("✅ Model and preprocessor loaded successfully!")
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        print(f"❌ Error loading model: {str(e)}")
        raise e

def log_prediction_to_dynamodb(customer_data, prediction_result):
    """Log prediction to DynamoDB"""
    try:
        if not prediction_table:
            return None
            
        from datetime import datetime
        import uuid
        
        prediction_id = f"pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        item = {
            'prediction_id': prediction_id,
            'timestamp': datetime.now().isoformat(),
            'customer_id': customer_data.get('customerID', 'unknown'),
            'churn_probability': Decimal(str(prediction_result['churn_probability'])),
            'churn_prediction': prediction_result['churn_prediction'],
            'risk_level': prediction_result['risk_level'],
            'model_version': prediction_result.get('model_version', 'v1'),
            'churn_threshold': Decimal(str(CHURN_THRESHOLD))
        }
        
        prediction_table.put_item(Item=item)
        print(f"✅ Prediction logged to DynamoDB: {prediction_id}")
        return prediction_id
        
    except Exception as e:
        print(f"❌ Error logging to DynamoDB: {str(e)}")
        return None

def prepare_features(raw_data):
    """Prepare features for prediction from raw input data"""
    data = raw_data.copy()
    
    # Define default values for all expected features
    default_values = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No', 
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'DSL',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 50.0,
        'TotalCharges': 600.0
    }
    
    # Fill missing values with defaults
    for key, default in default_values.items():
        if key not in data or data[key] is None:
            data[key] = default
    
    # Convert data types
    data['SeniorCitizen'] = int(data['SeniorCitizen'])
    data['tenure'] = int(data['tenure'])
    data['MonthlyCharges'] = float(data['MonthlyCharges'])
    data['TotalCharges'] = float(data['TotalCharges'])
    
    # Convert categorical variables
    categorical_mappings = {
        'gender': {'Female': 0, 'Male': 1},
        'Partner': {'No': 0, 'Yes': 1},
        'Dependents': {'No': 0, 'Yes': 1},
        'PhoneService': {'No': 0, 'Yes': 1},
        'MultipleLines': {'No': 0, 'No phone service': 1, 'Yes': 2},
        'InternetService': {'DSL': 0, 'Fiber optic': 1, 'No': 2},
        'OnlineSecurity': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'OnlineBackup': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'DeviceProtection': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'TechSupport': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'StreamingTV': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'StreamingMovies': {'No': 0, 'No internet service': 1, 'Yes': 2},
        'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
        'PaperlessBilling': {'No': 0, 'Yes': 1},
        'PaymentMethod': {'Bank transfer (automatic)': 0, 'Credit card (automatic)': 1, 
                         'Electronic check': 2, 'Mailed check': 3}
    }
    
    # Apply categorical mappings
    for feature, mapping in categorical_mappings.items():
        if feature in data and data[feature] in mapping:
            data[feature] = mapping[data[feature]]
        else:
            data[feature] = 0  # Default encoded value
    
    # Create feature array in exact order expected by model
    expected_features = model.feature_names_in_.tolist() if hasattr(model, 'feature_names_in_') else [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
        'MonthlyCharges', 'TotalCharges'
    ]
    
    features = [data[feature] for feature in expected_features]
    return features

def calculate_risk_level(churn_probability):
    """Calculate risk level based on probability and thresholds"""
    if churn_probability > HIGH_RISK_THRESHOLD:
        return "High Risk"
    elif churn_probability > CHURN_THRESHOLD:
        return "Medium Risk" 
    else:
        return "Low Risk"

def calculate_confidence(churn_probability):
    """Calculate confidence based on distance from threshold"""
    distance_from_threshold = abs(churn_probability - CHURN_THRESHOLD)
    if distance_from_threshold > 0.3:
        return "High"
    elif distance_from_threshold > 0.1:
        return "Medium"
    else:
        return "Low"

# Load model when application starts
load_model()

@app.route('/')
def home():
    """Home page with API information"""
    return jsonify({
        "message": "Customer Churn Prediction API",
        "status": "active", 
        "version": "1.0",
        "churn_threshold": CHURN_THRESHOLD,
        "dynamodb_logging": "enabled" if prediction_table else "disabled"
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "dynamodb_connected": prediction_table is not None,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict churn for a single customer with A/B testing support"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        print(f"📊 Received prediction request for customer: {data.get('customerID', 'unknown')}")
        
        # A/B Testing: Determine which model version to use
        model_version = "v1"  # Default
        if ab_manager:
            model_version = ab_manager.route_prediction_request()
        
        # Load the appropriate model version
        model_to_use = model
        model_path = 'models/random_forest_churn_model.pkl'
        if model_version != "v1":
            versioned_model_path = f'models/random_forest_churn_model_{model_version}.pkl'
            if os.path.exists(versioned_model_path):
                model_to_use = joblib.load(versioned_model_path)
                model_path = versioned_model_path
                print(f"🔄 Using model version: {model_version}")
            else:
                print(f"⚠️ Model version {model_version} not found, using default")
        
        # Prepare features for prediction
        features = prepare_features(data)
        features_df = pd.DataFrame([features], columns=model_to_use.feature_names_in_)
        
        # Make prediction
        churn_probability = model_to_use.predict_proba(features_df)[0][1]
        churn_prediction = churn_probability > CHURN_THRESHOLD
        
        # Generate results
        prediction_result = {
            "customer_id": data.get('customerID', 'unknown'),
            "churn_probability": float(churn_probability),
            "churn_prediction": bool(churn_prediction),
            "risk_level": calculate_risk_level(churn_probability),
            "confidence": calculate_confidence(churn_probability),
            "churn_threshold": CHURN_THRESHOLD,
            "model_version": model_version,  # Include model version in response
            "timestamp": datetime.now().isoformat()
        }
        
        # Log prediction to DynamoDB
        prediction_id = log_prediction_to_dynamodb(data, prediction_result)
        
        # A/B Testing: Log which model was used
        if ab_manager and prediction_id:
            ab_manager.log_ab_test_result(prediction_id, model_version)
        
        print(f"✅ Prediction completed - Probability: {churn_probability:.4f}, Risk: {prediction_result['risk_level']}, Model: {model_version}")
        
        return jsonify(prediction_result)
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Predict churn for multiple customers - SIMPLIFIED"""
    try:
        data = request.get_json()
        
        # Accept both formats
        if 'customers' in data:
            customers = data['customers']
        else:
            # Assume the entire payload is an array of customers
            customers = data if isinstance(data, list) else [data]
        
        if not customers:
            return jsonify({"error": "No customer data provided"}), 400
        
        print(f"📊 Processing batch prediction for {len(customers)} customers")
        
        results = []
        for customer in customers:
            try:
                features = prepare_features(customer)
                features_df = pd.DataFrame([features], columns=model.feature_names_in_)
                churn_probability = model.predict_proba(features_df)[0][1]
                
                result = {
                    "customer_id": customer.get('customerID', 'unknown'),
                    "churn_probability": float(churn_probability),
                    "churn_prediction": bool(churn_probability > CHURN_THRESHOLD),
                    "risk_level": calculate_risk_level(churn_probability)
                }
                results.append(result)
                
                # Log to DynamoDB
                log_prediction_to_dynamodb(customer, result)
                
            except Exception as e:
                results.append({
                    "customer_id": customer.get('customerID', 'unknown'),
                    "error": str(e)
                })
        
        # Calculate summary
        successful_predictions = [r for r in results if 'error' not in r]
        high_risk_count = sum(1 for r in successful_predictions if r.get('risk_level') == 'High Risk')
        medium_risk_count = sum(1 for r in successful_predictions if r.get('risk_level') == 'Medium Risk')
        low_risk_count = sum(1 for r in successful_predictions if r.get('risk_level') == 'Low Risk')
        
        return jsonify({
            "predictions": results,
            "total_customers": len(results),
            "successful_predictions": len(successful_predictions),
            "high_risk_count": high_risk_count,
            "medium_risk_count": medium_risk_count,
            "low_risk_count": low_risk_count,
            "churn_threshold": CHURN_THRESHOLD
        })
        
    except Exception as e:
        print(f"❌ Batch prediction error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/analytics/summary', methods=['GET'])
def get_analytics_summary():
    """Get REAL analytics from DynamoDB"""
    try:
        if not prediction_table:
            return jsonify({
                "message": "DynamoDB not connected",
                "demo_data": {
                    "total_predictions": 65,
                    "risk_distribution": {"high_risk": 15, "medium_risk": 25, "low_risk": 25},
                    "average_churn_probability": 0.42
                }
            })
        
        # Get all predictions from DynamoDB
        response = prediction_table.scan()
        predictions = response.get('Items', [])
        
        if not predictions:
            return jsonify({
                "message": "No prediction data available",
                "total_predictions": 0,
                "risk_distribution": {"high_risk": 0, "medium_risk": 0, "low_risk": 0},
                "average_churn_probability": 0
            })
        
        # Calculate REAL analytics from your 65 records
        total_predictions = len(predictions)
        
        # Count risk levels
        high_risk_count = sum(1 for p in predictions if p.get('risk_level') == 'High Risk')
        medium_risk_count = sum(1 for p in predictions if p.get('risk_level') == 'Medium Risk')
        low_risk_count = sum(1 for p in predictions if p.get('risk_level') == 'Low Risk')
        
        # Calculate average churn probability
        churn_probs = []
        for p in predictions:
            if 'churn_probability' in p:
                # Handle Decimal type from DynamoDB
                prob = float(p['churn_probability'])
                churn_probs.append(prob)
        
        avg_churn_prob = sum(churn_probs) / len(churn_probs) if churn_probs else 0
        
        return jsonify({
            "total_predictions": total_predictions,
            "risk_distribution": {
                "high_risk": high_risk_count,
                "medium_risk": medium_risk_count, 
                "low_risk": low_risk_count
            },
            "average_churn_probability": round(avg_churn_prob, 4),
            "data_source": "dynamodb_live_data",
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"❌ Analytics error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/model/versions', methods=['GET'])
def get_model_versions():
    """Get model versions - SIMPLIFIED"""
    return jsonify({
        "model_versions": [
            {
                "model_version": "v1",
                "status": "production",
                "accuracy": 0.7956,
                "features_count": 19,
                "training_date": "2025-10-22"
            }
        ]
    })

@app.route('/model/ab-testing', methods=['POST'])
def configure_ab_testing():
    """Configure A/B testing for models"""
    try:
        if not ab_manager:
            return jsonify({"error": "A/B testing not available"}), 503
        
        data = request.get_json()
        if not data:
            return jsonify({"error": "No configuration data provided"}), 400
        
        model_version = data.get('model_version')
        traffic_percentage = data.get('traffic_percentage', 0)
        
        if not model_version:
            return jsonify({"error": "Model version required"}), 400
        
        # Update traffic allocation
        success = ab_manager.update_traffic_allocation(model_version, traffic_percentage)
        
        if success:
            return jsonify({
                "message": f"A/B testing configured for model {model_version}",
                "model_version": model_version,
                "traffic_percentage": traffic_percentage
            })
        else:
            return jsonify({"error": "Failed to configure A/B testing"}), 500
            
    except Exception as e:
        print(f"❌ A/B testing configuration error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/model/ab-testing/status', methods=['GET'])
def get_ab_testing_status():
    """Get current A/B testing status"""
    try:
        if not ab_manager:
            return jsonify({"error": "A/B testing not available"}), 503
        
        active_models = ab_manager.get_active_models()
        
        return jsonify({
            "active_models": active_models,
            "total_active_models": len(active_models)
        })
        
    except Exception as e:
        print(f"❌ A/B testing status error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)