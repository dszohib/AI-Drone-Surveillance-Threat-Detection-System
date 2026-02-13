import joblib
import pandas as pd
import os

from config import MODEL_PATH, ALERTS_PATH
from feature_extraction import extract_features


THREAT_LEVELS = {
    "person": "MEDIUM",
    "vehicle": "LOW",
    "unknown": "HIGH"
}


def predict_threat(image_path):
    model = joblib.load(MODEL_PATH)

    features = extract_features(image_path)

    if features is None:
        return None

    pred = model.predict([features])[0]

    threat_level = THREAT_LEVELS.get(pred, "UNKNOWN")

    return pred, threat_level


def generate_alert(image_path):
    result = predict_threat(image_path)

    if result is None:
        print("❌ Invalid image:", image_path)
        return

    obj_type, threat = result

    row = {
        "image_path": image_path,
        "detected_object": obj_type,
        "threat_level": threat
    }

    df = pd.DataFrame([row])

    df.to_csv(
        ALERTS_PATH,
        mode="a",
        header=not os.path.exists(ALERTS_PATH),
        index=False
    )

    print("🚨 ALERT GENERATED!")
    print("Object:", obj_type)
    print("Threat Level:", threat)
    print("Saved:", ALERTS_PATH)


if __name__ == "__main__":
    test_img = "data/raw/unknown/unknown_0.png"
    generate_alert(test_img)
