from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import joblib
import os

def train_model(X_train, y_train, X_test, y_test, save_dir="models"):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Model Performance → R²: {r2:.3f} | RMSE: {rmse:.2f}")

    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, f"{save_dir}/rf_model.pkl")

    return model
