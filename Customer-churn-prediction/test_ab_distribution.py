import requests
import json
from collections import Counter

# Test A/B testing distribution
def test_ab_distribution(num_requests=100):
    model_versions = []
    
    # Sample customer data
    customer_data = {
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
    
    print(f"Making {num_requests} prediction requests to test A/B distribution...")
    
    for i in range(num_requests):
        customer_data["customerID"] = f"TEST_{i}"
        
        try:
            response = requests.post(
                "http://localhost:5000/predict",
                json=customer_data,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                result = response.json()
                model_version = result.get("model_version", "unknown")
                model_versions.append(model_version)
                if (i + 1) % 10 == 0:  # Print progress every 10 requests
                    print(f"Completed {i + 1}/{num_requests} requests")
            else:
                print(f"Request {i} failed with status {response.status_code}")
                
        except Exception as e:
            print(f"Error on request {i}: {e}")
    
    # Analyze distribution
    counter = Counter(model_versions)
    print("\n" + "="*50)
    print("A/B TESTING DISTRIBUTION RESULTS")
    print("="*50)
    
    for model, count in counter.items():
        percentage = (count / num_requests) * 100
        print(f"Model {model}: {count}/{num_requests} requests ({percentage:.1f}%)")
    
    print("\nExpected distribution: 80% v1, 20% v2")
    print("Note: Small sample sizes may not perfectly match expected distribution")

if __name__ == "__main__":
    test_ab_distribution(50)  # Test with 50 requests