import cv2
import numpy as np


def extract_features(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return None

    img = cv2.resize(img, (128, 128))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size

    # Mean intensity
    mean_intensity = np.mean(gray)

    # Standard deviation
    std_intensity = np.std(gray)

    # Contours count (objects count)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = len(contours)

    return np.array([edge_density, mean_intensity, std_intensity, contour_count])
