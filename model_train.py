import joblib
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model():
    # 1. Load the classic Iris dataset
    print("Loading dataset...")
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target

    # 2. Split into training and testing sets (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Create and train a Random Forest Classifier
    # We use scikit-learn as requested
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained successfully with accuracy: {accuracy * 100:.2f}%")

    # 5. Save the trained model to a file
    # We also save the target names to help the API translate indices to species
    model_data = {
        'model': model,
        'target_names': iris.target_names.tolist(),
        'feature_names': iris.feature_names
    }
    joblib.dump(model_data, 'model.pkl')
    print("Model saved as model.pkl")

if __name__ == "__main__":
    train_model()
