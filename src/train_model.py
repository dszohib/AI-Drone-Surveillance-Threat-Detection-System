import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

from config import PERSON_DIR, VEHICLE_DIR, UNKNOWN_DIR, MODEL_PATH, REPORT_PATH
from feature_extraction import extract_features


def load_data():
    X = []
    y = []

    print("📌 Loading person images...")
    for file in os.listdir(PERSON_DIR):
        if file.endswith(".png"):
            feat = extract_features(os.path.join(PERSON_DIR, file))
            if feat is not None:
                X.append(feat)
                y.append("person")

    print("📌 Loading vehicle images...")
    for file in os.listdir(VEHICLE_DIR):
        if file.endswith(".png"):
            feat = extract_features(os.path.join(VEHICLE_DIR, file))
            if feat is not None:
                X.append(feat)
                y.append("vehicle")

    print("📌 Loading unknown images...")
    for file in os.listdir(UNKNOWN_DIR):
        if file.endswith(".png"):
            feat = extract_features(os.path.join(UNKNOWN_DIR, file))
            if feat is not None:
                X.append(feat)
                y.append("unknown")

    return np.array(X), np.array(y)


def train_model():
    print("🚀 Training Drone Surveillance Threat Detection Model...")

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("✅ Accuracy:", acc)
    print(report)

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w") as f:
        f.write("AI DRONE SURVEILLANCE THREAT DETECTION REPORT\n")
        f.write("============================================\n\n")
        f.write(f"Accuracy: {acc}\n\n")
        f.write(report)

    print("✅ Model saved:", MODEL_PATH)
    print("📌 Report saved:", REPORT_PATH)


if __name__ == "__main__":
    train_model()
