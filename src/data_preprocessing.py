import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)

    # Rename columns for consistency
    df.columns = df.columns.str.strip().str.lower()

    # Drop missing prices
    df = df.dropna(subset=['price'])

    # Select the features that exist in your CSV
    features = ['bedroom', 'space', 'room', 'lot', 'tax', 'bathroom', 'garage', 'condition']
    X = df[features]
    y = df['price']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale numeric columns
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
