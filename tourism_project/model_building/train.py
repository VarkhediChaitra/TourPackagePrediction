import os
import pandas as pd
import numpy as np
import joblib
import mlflow
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, recall_score, f1_score
import xgboost as xgb

def train_model(train_path, test_path, model_export_dir):
    # Load datasets
    print("Loading split datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=['ProdTaken'])
    y_train = train_df['ProdTaken']
    X_test = test_df.drop(columns=['ProdTaken'])
    y_test = test_df['ProdTaken']

    # Identify columns
    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    num_cols = X_train.select_dtypes(exclude=['object']).columns.tolist()

    # Build Preprocessing Pipeline
    num_transformer = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler()
    )

    cat_transformer = make_pipeline(
        SimpleImputer(strategy='most_frequent'),
        OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    )

    preprocessor = make_column_transformer(
        (num_transformer, num_cols),
        (cat_transformer, cat_cols)
    )

    # Full ML Pipeline with XGBoost Classifier
    full_pipeline = make_pipeline(
        preprocessor,
        xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    )

    # Define Hyperparameter Tuning Grid
    param_grid = {
        'xgbclassifier__n_estimators': [50, 100],
        'xgbclassifier__max_depth': [3, 5, 7],
        'xgbclassifier__learning_rate': [0.05, 0.1, 0.2]
    }

    # Configure MLflow experiment tracking
    mlflow.set_experiment("Tourism_Package_Prediction")
    
    with mlflow.start_run():
        print("Running Hyperparameter Tuning (Grid Search)...")
        grid_search = GridSearchCV(full_pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"Best Parameters Found: {best_params}")
        
        # Log best parameters to MLflow
        for param_name, param_val in best_params.items():
            mlflow.log_param(param_name, param_val)

        # Evaluate Model
        preds = best_model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        
        print("\n--- Model Evaluation ---")
        print(classification_report(y_test, preds))
        
        # Log metrics to MLflow
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        
        # Log model object to MLflow
        mlflow.sklearn.log_model(
            best_model,
            "model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        
        # Ensure target export directory exists
        os.makedirs(model_export_dir, exist_ok=True)
        model_path = os.path.join(model_export_dir, 'model.joblib')
        
        # Save best model to local deployment path
        joblib.dump(best_model, model_path)
        print(f"Best model saved successfully to: {model_path}")

if __name__ == '__main__':
    train_model(
        'tourism_project/data/train.csv',
        'tourism_project/data/test.csv',
        'tourism_project/deployment'
    )
