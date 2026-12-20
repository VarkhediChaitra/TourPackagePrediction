import os
import pandas as pd
from sklearn.model_selection import train_test_split

def preprocess_and_split(input_path, output_dir):
    print(f"Loading raw data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # List of columns to drop if present (e.g., indices, IDs)
    cols_to_drop = ['Unnamed: 0', 'CustomerID']
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    
    if cols_to_drop:
        print(f"Dropping unnecessary columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
        
    # Target variable check
    if 'ProdTaken' not in df.columns:
        raise ValueError("Target variable 'ProdTaken' not found in dataset!")
        
    # Split into train and test sets (80/20 split with stratification on the target)
    print("Splitting data into train and test sets...")
    train_df, test_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['ProdTaken']
    )
    
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save splits as CSV files locally
    train_path = os.path.join(output_dir, 'train.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Training set saved to: {train_path} (Shape: {train_df.shape})")
    print(f"Testing set saved to: {test_path} (Shape: {test_df.shape})")

if __name__ == '__main__':
    preprocess_and_split('tourism_project/data/tourism.csv', 'tourism_project/data')
