import os
import pandas as pd

def register_data(file_path):
    print(f"Loading dataset from {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Expected columns based on data description
    expected_columns = [
        'CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 
        'Occupation', 'Gender', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 
        'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 
        'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome', 
        'PitchSatisfactionScore', 'ProductPitched', 'NumberOfFollowups', 'DurationOfPitch'
    ]
    
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        print(f"Warning: Some expected columns are missing from the dataset: {missing_cols}")
    else:
        print("Validation Success: All expected columns are present in the dataset.")
        
    print(f"Dataset registered successfully!")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\n--- Dataset Column Info ---")
    print(df.info())
    return df

if __name__ == '__main__':
    csv_path = 'tourism_project/data/tourism.csv'
    register_data(csv_path)
