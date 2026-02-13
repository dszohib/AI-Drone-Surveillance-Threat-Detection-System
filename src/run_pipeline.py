import os
from generate_dataset import generate_dataset
from train_model import train_model
from threat_predictor import generate_alert


def run_pipeline():
    print("🚀 Running Drone Surveillance Threat Detection Pipeline...\n")

    if not os.path.exists("data/raw/person") or len(os.listdir("data/raw/person")) == 0:
        print("⚠️ Dataset not found. Generating dataset...")
        generate_dataset(samples_per_class=300)

    train_model()

    print("\n📌 Running sample threat predictions...\n")

    generate_alert("data/raw/person/person_0.png")
    generate_alert("data/raw/vehicle/vehicle_0.png")
    generate_alert("data/raw/unknown/unknown_0.png")

    print("\n✅ Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_pipeline()
