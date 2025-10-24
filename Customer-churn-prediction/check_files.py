import os
import pandas as pd

print("=== FILE SYSTEM CHECK ===")

# Check if files exist
files_to_check = [
    'data/processed/train_data.csv',
    'data/processed/test_data.csv',
    'models/',
    'config.yaml'
]

for file_path in files_to_check:
    exists = os.path.exists(file_path)
    status = "✅ EXISTS" if exists else "❌ MISSING"
    print(f"{status}: {file_path}")
    
    if exists and file_path.endswith('.csv'):
        try:
            df = pd.read_csv(file_path)
            print(f"    Shape: {df.shape}, Columns: {list(df.columns)}")
        except Exception as e:
            print(f"    Error reading: {e}")

print("\n=== CURRENT DIRECTORY ===")
print(f"Working dir: {os.getcwd()}")
print(f"Files in current dir: {os.listdir('.')}")