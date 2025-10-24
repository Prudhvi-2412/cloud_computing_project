import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib
from utils import load_config, save_processed_data

class DataPreprocessor:
    def __init__(self):
        self.config = load_config()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer_num = SimpleImputer(strategy='median')
        self.imputer_cat = SimpleImputer(strategy='most_frequent')
        
    def load_data(self):
        """Load raw dataset from Kaggle"""
        try:
            data = pd.read_csv(self.config['data']['raw_path'])
            print(f"Data loaded successfully! Shape: {data.shape}")
            return data
        except FileNotFoundError:
            print("Dataset not found! Please download from Kaggle and place in data/raw/")
            return self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data if Kaggle dataset is not available"""
        print("Creating sample data for testing...")
        np.random.seed(42)
        n_samples = 1000
        
        sample_data = {
            'customerID': [f'CUST_{i:05d}' for i in range(1, n_samples + 1)],
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'Partner': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['Yes', 'No'], n_samples),
            'tenure': np.random.randint(1, 72, n_samples),
            'PhoneService': np.random.choice(['Yes', 'No'], n_samples),
            'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
            'MonthlyCharges': np.random.uniform(20, 100, n_samples),
            'TotalCharges': np.random.uniform(50, 5000, n_samples),
            'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.2, 0.8])
        }
        
        df = pd.DataFrame(sample_data)
        df.to_csv(self.config['data']['raw_path'], index=False)
        print("Sample data created and saved!")
        return df
    
    def explore_data(self, data):
        """Basic data exploration"""
        print("=== DATA EXPLORATION ===")
        print(f"Dataset Shape: {data.shape}")
        print("\nFirst 5 rows:")
        print(data.head())
        print("\nData Types:")
        print(data.dtypes)
        print("\nMissing Values:")
        print(data.isnull().sum())
        print("\nBasic Statistics:")
        print(data.describe())
        
        if 'Churn' in data.columns:
            print(f"\nChurn Distribution:")
            print(data['Churn'].value_counts())
            if 'Yes' in data['Churn'].values:
                churn_rate = data['Churn'].value_counts(normalize=True)['Yes']
                print(f"Churn Rate: {churn_rate:.2%}")
    
    def handle_missing_values(self, data):
        """Handle missing values in the dataset"""
        print("\n=== HANDLING MISSING VALUES ===")
        
        # Check for empty strings and whitespace
        data = data.replace(' ', np.nan)
        
        # Convert TotalCharges to numeric, handling errors
        if 'TotalCharges' in data.columns:
            data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
        
        # Separate numerical and categorical columns
        numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
        
        # Remove customerID from categorical columns if exists
        if 'customerID' in categorical_cols:
            categorical_cols.remove('customerID')
        
        print(f"Numerical columns: {numerical_cols}")
        print(f"Categorical columns: {categorical_cols}")
        
        # Handle numerical missing values
        if numerical_cols:
            data[numerical_cols] = self.imputer_num.fit_transform(data[numerical_cols])
            print("Missing numerical values handled using median strategy")
        
        # Handle categorical missing values
        if categorical_cols:
            data[categorical_cols] = self.imputer_cat.fit_transform(data[categorical_cols])
            print("Missing categorical values handled using most_frequent strategy")
        
        return data
    
    def encode_categorical_variables(self, data):
        """Encode categorical variables"""
        print("\n=== ENCODING CATEGORICAL VARIABLES ===")
        
        categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target variable if it exists
        if 'Churn' in categorical_cols:
            categorical_cols.remove('Churn')
        
        # Remove customerID if it exists
        if 'customerID' in categorical_cols:
            categorical_cols.remove('customerID')
        
        for col in categorical_cols:
            if data[col].nunique() <= 10:  # Encode only if reasonable number of categories
                self.label_encoders[col] = LabelEncoder()
                data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
                print(f"Encoded column: {col} (Unique values: {data[col].nunique()})")
        
        # Encode target variable (Churn with capital C)
        if 'Churn' in data.columns:
            data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0, '1': 1, '0': 0})
            print("Encoded target variable: Churn")
        
        return data
    
    def scale_numerical_features(self, data):
        """Scale numerical features"""
        print("\n=== SCALING NUMERICAL FEATURES ===")
        
        numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target variable and customerID if they are numerical
        if 'Churn' in numerical_cols:
            numerical_cols.remove('Churn')
        
        # We don't have customerID in numerical cols, but just in case
        if 'customerID' in numerical_cols:
            numerical_cols.remove('customerID')
        
        if numerical_cols:
            data[numerical_cols] = self.scaler.fit_transform(data[numerical_cols])
            print(f"Scaled numerical columns: {numerical_cols}")
        
        return data
    
    def split_data(self, data):
        """Split data into train and test sets"""
        print("\n=== SPLITTING DATA ===")
        
        # Check if Churn column exists (with capital C)
        if 'Churn' not in data.columns:
            raise KeyError("Churn column not found in dataset. Available columns: " + str(data.columns.tolist()))
        
        # Separate features and target
        X = data.drop('Churn', axis=1)
        y = data['Churn']
        
        # Remove customerID from features as it's not useful for prediction
        if 'customerID' in X.columns:
            X = X.drop('customerID', axis=1)
            print("Removed customerID from features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config['model']['test_size'],
            random_state=self.config['model']['random_state'],
            stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Testing set: {X_test.shape}")
        print(f"Train churn rate: {y_train.mean():.2%}")
        print(f"Test churn rate: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self):
        """Save preprocessing objects"""
        preprocessing_objects = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'imputer_num': self.imputer_num,
            'imputer_cat': self.imputer_cat
        }
        
        joblib.dump(preprocessing_objects, self.config['model']['preprocessor_path'])
        print("Preprocessing objects saved!")
    
    def run_pipeline(self):
        """Run complete preprocessing pipeline"""
        print("STARTING DATA PREPROCESSING PIPELINE")
        
        # Load data
        data = self.load_data()
        
        # Explore data
        self.explore_data(data)
        
        # Handle missing values
        data = self.handle_missing_values(data)
        
        # Encode categorical variables
        data = self.encode_categorical_variables(data)
        
        # Scale numerical features
        data = self.scale_numerical_features(data)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(data)
        
        # Save processed data
        save_processed_data(X_train, X_test, y_train, y_test, self.config)
        
        # Save preprocessor
        self.save_preprocessor()
        
        print("\n=== PREPROCESSING COMPLETED SUCCESSFULLY! ===")
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.run_pipeline()