import requests
import json
import time
import sys

# API base URL
BASE_URL = "http://localhost:5000"

def wait_for_api(timeout=30):
    """Wait for API to become available"""
    print("Waiting for API to start...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                print("API is ready!")
                return True
        except requests.exceptions.ConnectionError:
            print(".", end="", flush=True)
            time.sleep(2)
    
    print(f"\nAPI not available after {timeout} seconds")
    return False

def test_health():
    """Test health endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=10)
        print("Health Check:", response.json())
        return True
    except requests.exceptions.ConnectionError:
        print("❌ API is not running! Please start the Flask server first.")
        print("Run: python app/main.py")
        return False
    except Exception as e:
        print(f"Health check error: {e}")
        return False

def test_single_prediction():
    """Test single customer prediction"""
    try:
        sample_customer = {
            "customerID": "TEST_001",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0,
            "TotalCharges": 1020.0
        }
        
        response = requests.post(f"{BASE_URL}/predict", json=sample_customer, timeout=10)
        print("Single Prediction Result:")
        print(json.dumps(response.json(), indent=2))
        return True
        
    except Exception as e:
        print(f"Single prediction error: {e}")
        return False

def test_batch_prediction():
    """Test batch prediction"""
    try:
        sample_customers = {
            "customers": [
                {
                    "customerID": "TEST_001",
                    "gender": "Female",
                    "SeniorCitizen": 0,
                    "Partner": "Yes",
                    "Dependents": "No",
                    "tenure": 12,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "Fiber optic",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "Yes",
                    "StreamingMovies": "Yes",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 85.0,
                    "TotalCharges": 1020.0
                },
                {
                    "customerID": "TEST_002",
                    "gender": "Male",
                    "SeniorCitizen": 1,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": 45,
                    "PhoneService": "Yes",
                    "MultipleLines": "Yes",
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "OnlineBackup": "Yes",
                    "DeviceProtection": "Yes",
                    "TechSupport": "Yes",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Two year",
                    "PaperlessBilling": "No",
                    "PaymentMethod": "Credit card",
                    "MonthlyCharges": 45.0,
                    "TotalCharges": 2025.0
                }
            ]
        }
        
        response = requests.post(f"{BASE_URL}/batch_predict", json=sample_customers, timeout=10)
        print("Batch Prediction Result:")
        print(json.dumps(response.json(), indent=2))
        return True
        
    except Exception as e:
        print(f"Batch prediction error: {e}")
        return False

if __name__ == "__main__":
    print("Testing Customer Churn Prediction API...")
    print("=" * 60)
    
    # Wait for API to be ready
    if not wait_for_api():
        sys.exit(1)
    
    # Test health endpoint
    print("\n1. Testing Health Endpoint:")
    if not test_health():
        sys.exit(1)
    
    # Test single prediction
    print("\n2. Testing Single Prediction:")
    if not test_single_prediction():
        sys.exit(1)
    
    # Test batch prediction
    print("\n3. Testing Batch Prediction:")
    if not test_batch_prediction():
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✅ All tests completed successfully!")
    print("🎉 Your Customer Churn Prediction API is working perfectly!")