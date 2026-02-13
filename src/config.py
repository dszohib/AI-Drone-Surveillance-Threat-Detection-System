import os

PERSON_DIR = "data/raw/person"
VEHICLE_DIR = "data/raw/vehicle"
UNKNOWN_DIR = "data/raw/unknown"

MODEL_PATH = "models/threat_detector.pkl"
REPORT_PATH = "outputs/evaluation_report.txt"
ALERTS_PATH = "outputs/alerts.csv"

os.makedirs(PERSON_DIR, exist_ok=True)
os.makedirs(VEHICLE_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
