from src.data_preprocessing import load_and_preprocess_data
from src.model_training import train_model
import joblib
import os

if __name__ == "__main__":
    dataset_path = "data/chicago_housing.csv"

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
    else:
        print("✅ Dataset found! Training model...")
        X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(dataset_path)
        joblib.dump(scaler, "models/scaler.pkl")
        model = train_model(X_train, y_train, X_test, y_test)
        print("🎉 Model training complete! Files saved in /models/")
