import os
import cv2
import numpy as np
import random

from config import PERSON_DIR, VEHICLE_DIR, UNKNOWN_DIR


def create_drone_background(size=128):
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Grey background (drone camera view)
    img[:] = random.randint(80, 130)

    # Noise for realism
    noise = np.random.randint(0, 40, (size, size, 3), dtype=np.uint8)
    img = cv2.add(img, noise)

    return img


def draw_person(img):
    output = img.copy()
    x, y = random.randint(30, 90), random.randint(30, 90)

    # Person = small vertical rectangle
    cv2.rectangle(output, (x, y), (x+8, y+20), (0, 0, 0), -1)
    return output


def draw_vehicle(img):
    output = img.copy()
    x, y = random.randint(20, 80), random.randint(40, 90)

    # Vehicle = bigger rectangle
    cv2.rectangle(output, (x, y), (x+40, y+20), (0, 0, 0), -1)

    # wheels
    cv2.circle(output, (x+8, y+20), 4, (50, 50, 50), -1)
    cv2.circle(output, (x+32, y+20), 4, (50, 50, 50), -1)

    return output


def draw_unknown(img):
    output = img.copy()
    x, y = random.randint(20, 100), random.randint(20, 100)

    # Unknown = random circle object
    radius = random.randint(8, 20)
    cv2.circle(output, (x, y), radius, (0, 0, 0), -1)

    return output


def generate_dataset(samples_per_class=300):
    print("🚁 Generating Drone Surveillance Dataset...")

    for i in range(samples_per_class):
        base = create_drone_background()

        # Person
        person_img = draw_person(base)
        cv2.imwrite(os.path.join(PERSON_DIR, f"person_{i}.png"), person_img)

        # Vehicle
        vehicle_img = draw_vehicle(base)
        cv2.imwrite(os.path.join(VEHICLE_DIR, f"vehicle_{i}.png"), vehicle_img)

        # Unknown
        unknown_img = draw_unknown(base)
        cv2.imwrite(os.path.join(UNKNOWN_DIR, f"unknown_{i}.png"), unknown_img)

    print("✅ Dataset Generated Successfully!")


if __name__ == "__main__":
    generate_dataset()
