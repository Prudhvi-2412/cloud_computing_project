#!/usr/bin/env python3
"""
Test script for A/B testing functionality
"""

import requests
import json
import time
import numpy as np
from collections import defaultdict

# API base URL
BASE_URL = "http://localhost:5000"

def test_health():
    """Test if API is healthy"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ API is healthy")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def configure_ab_testing(model_version, traffic_percentage):
    """Configure A/B testing for a model version"""
    try:
        payload = {
            "model_version": model_version,
            "traffic_percentage": traffic_percentage
        }
        
        response = requests.post(
            f"{BASE_URL}/model/ab-testing",
            json=payload,
            timeout=10
        )
        
        if response.status_code == 200:
            print(f"✅ A/B testing configured for {model_version} with {traffic_percentage}% traffic")
            return True
        else:
            print(f"❌ A/B testing configuration failed: {response.status_code}")
            print(response.text)
            return False
    except Exception as e:
        print(f"❌ A/B testing configuration error: {e}")
        return False

def get_ab_testing_status():
    """Get current A/B testing status"""
    try:
        response = requests.get(f"{BASE_URL}/model/ab-testing/status", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print("📊 A/B Testing Status:")
            for model in data.get("active_models", []):
                print(f"  - Version: {model['model_version']}, "
                      f"Traffic: {model['traffic_percentage']}%, "
                      f"Accuracy: {model['accuracy']:.4f}")
            return data
        else:
            print(f"❌ Failed to get A/B testing status: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Error getting A/B testing status: {e}")
        return None

def test_single_prediction():
    """Test single prediction"""
    try:
        # Sample customer data
        sample_customer = {
            "customerID": "TEST_AB_001",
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
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=sample_customer,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction completed - Model: {result['model_version']}, "
                  f"Churn Probability: {result['churn_probability']:.4f}")
            return result['model_version']
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return None

def test_ab_distribution(num_requests=100):
    """Test A/B distribution by making multiple requests"""
    print(f"\n🧪 Testing A/B distribution with {num_requests} requests...")
    
    model_counts = defaultdict(int)
    
    for i in range(num_requests):
        model_version = test_single_prediction()
        if model_version:
            model_counts[model_version] += 1
        # Small delay to avoid overwhelming the API
        time.sleep(0.1)
    
    print("\n📊 A/B Testing Distribution Results:")
    for model, count in model_counts.items():
        percentage = (count / num_requests) * 100
        print(f"  - Model {model}: {count}/{num_requests} ({percentage:.1f}%)")
    
    return dict(model_counts)

def main():
    """Main test function"""
    print("🧪 A/B Testing Functionality Test")
    print("=" * 50)
    
    # Test 1: Check if API is healthy
    if not test_health():
        print("❌ API is not healthy, aborting tests")
        return
    
    # Test 2: Configure A/B testing (for demo purposes)
    print("\n1. Configuring A/B testing...")
    # In a real scenario, you would have trained and registered model v2
    # For demo, we'll just show how to configure it
    
    # Test 3: Check A/B testing status
    print("\n2. Checking A/B testing status...")
    status = get_ab_testing_status()
    
    # Test 4: Test prediction routing
    print("\n3. Testing prediction routing...")
    model_version = test_single_prediction()
    
    # Test 5: Test A/B distribution
    print("\n4. Testing A/B distribution...")
    distribution = test_ab_distribution(50)  # Use 50 requests for faster testing
    
    print("\n✅ A/B Testing tests completed!")

if __name__ == "__main__":
    main()