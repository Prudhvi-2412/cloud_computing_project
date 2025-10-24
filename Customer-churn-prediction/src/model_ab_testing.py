import joblib
import boto3
import pandas as pd
import numpy as np
from datetime import datetime
import os
from typing import Dict, List, Optional, Tuple
import yaml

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
        except Exception as e:
            print(f"❌ DynamoDB initialization failed: {e}")
            self.dynamodb = None
            self.model_table = None
            self.prediction_table = None
        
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
            return models
            
        except Exception as e:
            print(f"❌ Error fetching active models: {e}")
            return []
    
    def route_prediction_request(self) -> str:
        """Route prediction request to appropriate model based on traffic allocation"""
        try:
            active_models = self.get_active_models()
            
            if not active_models:
                return "v1"
            
            # Filter models that actually have model files
            valid_models = []
            for model in active_models:
                model_version = model.get('model_version', 'v1')
                model_path = f"models/random_forest_churn_model_{model_version}.pkl"
                
                # v1 always exists, for others check file existence
                if model_version == "v1" or os.path.exists(model_path):
                    valid_models.append(model)
            
            if not valid_models:
                return "v1"
            
            # Create cumulative distribution
            total_traffic = sum(model.get('traffic_percentage', 0) for model in valid_models)
            if total_traffic == 0:
                return "v1"
            
            # Normalize traffic percentages
            normalized_weights = [model.get('traffic_percentage', 0) / total_traffic for model in valid_models]
            
            # Select model based on weights
            selected_idx = np.random.choice(len(valid_models), p=normalized_weights)
            selected_model = valid_models[selected_idx]
            
            return selected_model['model_version']
            
        except Exception as e:
            print(f"❌ Error in route_prediction_request: {e}")
            return "v1"
    
    def log_ab_test_result(self, prediction_id: str, model_version: str, 
                          actual_result: Optional[bool] = None) -> bool:
        """Log A/B test results for model comparison"""
        try:
            if not self.prediction_table:
                return False
                
            # Update prediction record with model version
            self.prediction_table.update_item(
                Key={'prediction_id': prediction_id},
                UpdateExpression="SET model_version = :mv",
                ExpressionAttributeValues={
                    ':mv': model_version
                }
            )
            
            return True
            
        except Exception as e:
            print(f"❌ Error logging A/B test result: {e}")
            return False

def main():
    """Example usage of A/B testing manager"""
    ab_manager = ABTestingManager()
    
    # Example: Register a new model for A/B testing
    # ab_manager.register_model(
    #     model_path="models/random_forest_churn_model_v2.pkl",
    #     version="v2",
    #     accuracy=0.82,
    #     auc_score=0.85,
    #     traffic_percentage=20  # 20% of traffic
    # )
    
    # Example: Update traffic allocation
    # ab_manager.update_traffic_allocation("v1", 80)  # 80% of traffic
    # ab_manager.update_traffic_allocation("v2", 20)  # 20% of traffic
    
    # Example: Get routing decision
    model_version = ab_manager.route_prediction_request()
    print(f"Routing to model: {model_version}")

if __name__ == "__main__":
    main()