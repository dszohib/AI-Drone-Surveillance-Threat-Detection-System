# 🚁 AI Drone Surveillance Threat Detection System

This project detects objects from drone surveillance imagery and assigns threat levels.

---

## 🎯 Detected Classes
- Person
- Vehicle
- Unknown Object

---

## 🚨 Threat Levels
- Person → MEDIUM
- Vehicle → LOW
- Unknown → HIGH

---

## 🚀 Features
✅ Synthetic drone surveillance dataset generation (no Kaggle required)  
✅ Image feature extraction using OpenCV  
✅ RandomForest model training  
✅ Threat prediction system  
✅ Generates alert logs in CSV file  

---

## 📂 Folder Structure

AI-Drone-Surveillance-Threat-Detection-System/
│
├── data/raw/person/
├── data/raw/vehicle/
├── data/raw/unknown/
│
├── models/threat_detector.pkl
├── outputs/alerts.csv
├── outputs/evaluation_report.txt
│
├── src/
│   ├── config.py
│   ├── generate_dataset.py
│   ├── feature_extraction.py
│   ├── train_model.py
│   ├── threat_predictor.py
│   ├── run_pipeline.py
│
├── requirements.txt
└── README.md

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
# AI-Drone-Surveillance-Threat-Detection-System
