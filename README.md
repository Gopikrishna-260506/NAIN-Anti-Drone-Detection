# NAIN Anti-Drone Detection System

RF-Based Anti-Drone Detection System using HackRF One, Machine Learning and Raspberry Pi 5.

## Project Overview
An RF-based anti-drone detection system designed to identify drone-related radio frequency signals using machine learning.

## Technologies
- Python
- HackRF One
- Random Forest Classifier
- RF Signal Processing
- Raspberry Pi 5 (planned hardware integration)

## Machine Learning Model
Model file: nain_four_class_classifier.pkl

Classification categories:
- Drone
- WiFi
- Bluetooth
- Unknown

## Project Goal
Detect drone-related RF signals and provide detection status through a dashboard.

## Project Files
- docs/ - Google Colab classification notebook
- nain_four_class_classifier.pkl - Trained machine learning model
- README.md - Project documentation

## Disclaimer
This is a prototype system. RF classification does not guarantee identification of a drone.
