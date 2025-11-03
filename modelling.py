import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# Load preprocessed data
df = pd.read_csv('iris_preprocessing.csv')

X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species_encoded']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Setup MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Iris_Classification_Basic")

# Train model with autolog
with mlflow.start_run():
    mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Training complete!")
    print(f"Accuracy: {acc:.4f}")
    print(f"\nMLflow UI: http://127.0.0.1:5000")
    print("Silakan buka browser untuk melihat dashboard dan artifacts")
