import joblib
import boto3
import pandas as pd
import numpy as np
from datetime import datetime
import os
from typing import Dict, List, Optional, Tuple
import yaml
import random

def load_config():
    """Load configuration from YAML file"""
    try:
        with open('config.yaml', 'r') as file:
            return yaml.safe_load(file)
    except:
        return {}

class ABTestingManager:
    def __init__(self):
        self.config = load_config()
        try:
            self.dynamodb = boto3.resource('dynamodb', region_name='ap-south-1')
            self.model_table = self.dynamodb.Table('churn-model-registry')
            self.prediction_table = self.dynamodb.Table('churn-prediction-logs')
            print("✅ A/B Testing Manager initialized with DynamoDB")
        except Exception as e:
            print(f"❌ DynamoDB initialization failed: {e}")
            self.dynamodb = None
            self.model_table = None
            self.prediction_table = None
        
    def get_model_file_path(self, model_version: str) -> str:
        """Get the correct file path for a model version"""
        if model_version == "v1":
            return "models/random_forest_churn_model.pkl"  # v1 has no _v1 suffix
        else:
            return f"models/random_forest_churn_model_{model_version}.pkl"
    
    def register_model(self, model_path: str, version: str, accuracy: float, 
                      auc_score: float, traffic_percentage: int = 0) -> bool:
        """Register a new model version for A/B testing"""
        try:
            # Load model to get feature names
            model = joblib.load(model_path)
            feature_count = len(model.feature_names_in_) if hasattr(model, 'feature_names_in_') else 0
            
            # Register in DynamoDB
            self.model_table.put_item(Item={
                'model_version': version,
                'model_name': 'random_forest_churn_model',
                'accuracy': accuracy,
                'auc_score': auc_score,
                'training_date': datetime.now().strftime('%Y-%m-%d'),
                'features_count': feature_count,
                's3_model_path': f"models/random_forest_churn_model_{version}.pkl",
                'status': 'testing' if traffic_percentage > 0 else 'inactive',
                'traffic_percentage': traffic_percentage,
                'last_updated': datetime.now().isoformat()
            })
            
            print(f"✅ Model {version} registered with {traffic_percentage}% traffic")
            return True
            
        except Exception as e:
            print(f"❌ Error registering model: {e}")
            return False
    
    def update_traffic_allocation(self, version: str, traffic_percentage: int) -> bool:
        """Update traffic allocation for a model version"""
        try:
            self.model_table.update_item(
                Key={'model_version': version},
                UpdateExpression="SET traffic_percentage = :tp, #status = :s, last_updated = :lu",
                ExpressionAttributeValues={
                    ':tp': traffic_percentage,
                    ':s': 'active' if traffic_percentage > 0 else 'inactive',
                    ':lu': datetime.now().isoformat()
                },
                ExpressionAttributeNames={
                    '#status': 'status'
                }
            )
            
            print(f"✅ Model {version} traffic updated to {traffic_percentage}%")
            return True
            
        except Exception as e:
            print(f"❌ Error updating traffic allocation: {e}")
            return False
    
    def get_active_models(self) -> List[Dict]:
        """Get all active models with their traffic allocation"""
        try:
            if not self.model_table:
                print("⚠️ DynamoDB not available, returning empty list")
                return []
                
            response = self.model_table.scan(
                FilterExpression="#status IN (:active, :testing)",
                ExpressionAttributeValues={
                    ':active': 'active',
                    ':testing': 'testing'
                },
                ExpressionAttributeNames={
                    '#status': 'status'
                }
            )
            
            models = response.get('Items', [])
            # Sort by traffic percentage (descending)
            models.sort(key=lambda x: x.get('traffic_percentage', 0), reverse=True)
            print(f"📊 Found {len(models)} active models")
            return models
            
        except Exception as e:
            print(f"❌ Error fetching active models: {e}")
            return []
    
    def route_prediction_request(self) -> str:
        """Route prediction request to appropriate model based on traffic allocation"""
        try:
            active_models = self.get_active_models()
            
            if not active_models:
                print("🎯 No active models found, using v1 as default")
                return "v1"
            
            # Filter models that actually have model files
            valid_models = []
            for model in active_models:
                model_version = model.get('model_version', 'v1')
                model_path = self.get_model_file_path(model_version)
                
                # Check if model file exists
                if os.path.exists(model_path):
                    valid_models.append(model)
                    print(f"🎯 Model {model_version} is available at {model_path}")
                else:
                    print(f"⚠️ Model {model_version} file not found: {model_path}")
            
            if not valid_models:
                print("🎯 No valid models found, using v1 as fallback")
                return "v1"
            
            # Create cumulative distribution
            total_traffic = sum(model.get('traffic_percentage', 0) for model in valid_models)
            if total_traffic == 0:
                print("🎯 Total traffic is 0, using v1 as fallback")
                return "v1"
            
            # Normalize traffic percentages
            normalized_weights = [model.get('traffic_percentage', 0) / total_traffic for model in valid_models]
            
            # Generate random number for routing
            random_number = random.randint(1, 100)
            cumulative_weight = 0
            
            # Select model based on weights
            for i, model in enumerate(valid_models):
                cumulative_weight += normalized_weights[i] * 100
                if random_number <= cumulative_weight:
                    selected_version = model['model_version']
                    traffic_pct = model.get('traffic_percentage', 0)
                    print(f"🎯 A/B Routing: Random {random_number} -> {selected_version} (weight: {normalized_weights[i]*100:.1f}%, config: {traffic_pct}%)")
                    return selected_version
            
            # Fallback to first model
            selected_version = valid_models[0]['model_version']
            print(f"🎯 A/B Routing fallback: {selected_version}")
            return selected_version
            
        except Exception as e:
            print(f"❌ Error in route_prediction_request: {e}")
            import traceback
            traceback.print_exc()
            return "v1"
    
    def log_ab_test_result(self, prediction_id: str, model_version: str, 
                          actual_result: Optional[bool] = None) -> bool:
        """Log A/B test results for model comparison"""
        try:
            if not self.prediction_table:
                print("⚠️ Prediction table not available")
                return False
                
            # Update prediction record with model version
            self.prediction_table.update_item(
                Key={'prediction_id': prediction_id},
                UpdateExpression="SET model_version = :mv",
                ExpressionAttributeValues={
                    ':mv': model_version
                }
            )
            
            print(f"📝 Logged A/B test result: {prediction_id} -> {model_version}")
            return True
            
        except Exception as e:
            print(f"❌ Error logging A/B test result: {e}")
            return False
    
    def get_traffic_distribution(self) -> Dict:
        """Get current traffic distribution for all models"""
        try:
            active_models = self.get_active_models()
            distribution = {}
            
            for model in active_models:
                version = model.get('model_version', 'v1')
                traffic = model.get('traffic_percentage', 0)
                distribution[version] = traffic
            
            return distribution
            
        except Exception as e:
            print(f"❌ Error getting traffic distribution: {e}")
            return {"v1": 100}
    
    def set_traffic_distribution(self, distribution: Dict[str, int]) -> bool:
        """Set traffic distribution for multiple models at once"""
        try:
            total_traffic = sum(distribution.values())
            if total_traffic != 100:
                print(f"⚠️ Traffic distribution should sum to 100%, got {total_traffic}%")
                return False
            
            success_count = 0
            for version, traffic in distribution.items():
                if self.update_traffic_allocation(version, traffic):
                    success_count += 1
            
            if success_count == len(distribution):
                print(f"✅ Successfully set traffic distribution: {distribution}")
                return True
            else:
                print(f"❌ Failed to set some traffic allocations")
                return False
                
        except Exception as e:
            print(f"❌ Error setting traffic distribution: {e}")
            return False

def test_ab_functionality():
    """Test all A/B testing functionality"""
    print("=== TESTING A/B TESTING FUNCTIONALITY ===")
    
    ab_manager = ABTestingManager()
    
    # 1. Test getting active models
    print("\n1. 📊 Testing get_active_models...")
    active_models = ab_manager.get_active_models()
    print(f"Active models: {active_models}")
    
    # 2. Test traffic distribution
    print("\n2. 🚦 Testing traffic distribution...")
    distribution = ab_manager.get_traffic_distribution()
    print(f"Current distribution: {distribution}")
    
    # 3. Test routing
    print("\n3. 🎯 Testing prediction routing...")
    results = {'v1': 0, 'v2': 0}
    test_runs = 20
    
    for i in range(test_runs):
        model_version = ab_manager.route_prediction_request()
        results[model_version] = results.get(model_version, 0) + 1
        print(f"  Request {i+1:2d}: {model_version}")
    
    print(f"\nRouting results after {test_runs} requests:")
    for version, count in results.items():
        percentage = (count / test_runs) * 100
        print(f"  {version}: {count} times ({percentage:.1f}%)")
    
    # 4. Test model file paths
    print("\n4. 📁 Testing model file paths...")
    for version in ['v1', 'v2', 'v3']:
        path = ab_manager.get_model_file_path(version)
        exists = os.path.exists(path)
        status = "✅ EXISTS" if exists else "❌ MISSING"
        print(f"  {version}: {path} - {status}")
    
    return results

def main():
    """Example usage of A/B testing manager"""
    print("🤖 A/B Testing Manager Demo")
    print("=" * 50)
    
    # Run comprehensive tests
    test_ab_functionality()
    
    print("\n" + "=" * 50)
    print("Demo completed! Check the logs above for A/B testing status.")

if __name__ == "__main__":
    main()