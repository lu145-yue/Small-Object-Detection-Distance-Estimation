> ⚠️ Note: This repository provides the baseline YOLOv8 implementation and experimental setup used in our study.  
> The WiNAM-YOLOv8s model code is not included due to confidentiality and ongoing project restrictions.

# Bolt Distance Estimation System

This repository provides an integrated **real-time bolt detection and distance measurement system** based on **YOLOv8 + TensorRT + Intel RealSense D435i**.  
It combines deep learning–based visual detection with IMU-assisted motion state estimation and Kalman filtering for stable and accurate distance measurement, optimized for deployment on **Jetson Orin Nano**.

---
## 📂 Dataset Access

The dataset used for this project is publicly available on Google Drive:  
🔗 [Google Drive - dataset2](https://drive.google.com/drive/folders/13vBvAEKGdidkPS6_-wyktOvdSxzoPZ8D?usp=drive_link)

This dataset contains the images, labels, and configuration files used for small bolt detection and distance estimation.  
The data include `train`, `val`, and `test` subsets, along with the corresponding `data.yaml` configuration file, following the YOLO format.

## 📂 Project Structure

Small-Object-Detection-Distance-Estimation/
├── main.py # Main entry point
├── modules/
│ ├── motion_detector.py # IMU-based motion detection module
│ ├── kalman_filter.py # Kalman filter for distance smoothing
│ ├── depth_utils.py # ROI depth calculation utilities
│ ├── camera_utils.py # RealSense camera initialization and configuration
│ └── detection_thread.py # YOLOv8 detection + distance estimation thread
├── weights/
│ └── best.engine # TensorRT-optimized YOLOv8 model
├── requirements.txt # Environment dependencies
└── README.md # Project documentation


---

## 🚀 Features

- **YOLOv8 + TensorRT** for high-speed bolt detection  
- **Intel RealSense D435i** RGB-D and IMU fusion  
- **IMU-based motion detection** to handle dynamic measurement scenarios  
- **Kalman filtering** for robust distance smoothing  
- **ROI median filtering** for improved depth accuracy  
- **Jetson Orin Nano optimized**, achieving real-time performance (~38 FPS)

---

## 🧠 System Overview

The system captures synchronized RGB, depth, accelerometer, and gyroscope data from the RealSense D435i camera.  
Detected bolt regions are extracted by YOLOv8, and the corresponding depth ROI is used for distance calculation.  
IMU motion data determines whether the system is moving, dynamically adjusting the Kalman filter parameters for improved stability.

---

## 🛠️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/lu145-yue/Small-Object-Detection-Distance-Estimation.git
cd bolt_distance_estimation
```

### 2️⃣ Install dependencies
It is recommended to use **Python ≥ 3.8** and create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

3️⃣ Prepare weights
Place your trained TensorRT model under:
```bash
weights/best.engine
```

If you have a .pt model, convert it to TensorRT using:
```bash
yolo export model=best.pt format=engine device=0
```

▶️ Usage
Run the main program
```bash
python main.py
```
Press Q to quit.

The display window shows:

Detected bolts and bounding boxes

Estimated distance (meters)

Current motion state (moving / stable)

Real-time FPS

📜 License

This project is released under the MIT License — free for academic and commercial use with proper citation.