# YOLOv8 Video Object Detection App (Streamlit)

![YOLOv8](https://img.shields.io/badge/YOLO-v8-00FFFF.svg?logo=ultralytics)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

A **beautiful, fast, and easy-to-use** video object detection web app powered by **Ultralytics YOLOv8** and **Streamlit**.

Upload any video → Get real-time object detection with bounding boxes → Download **annotated video** + **detailed CSV report**.

Perfect for portfolios, demos, hackathons, or deploying your custom-trained YOLOv8 models!

---

## Features

- Supports `mp4`, `avi`, `mov`, `mkv` videos
- Real-time inference using your custom `best.pt`
- Adjustable **confidence threshold** & **frame sampling** (for speed)
- Automatic GPU/CPU detection
- Live progress bar
- Download **annotated output video**
- Download **CSV report** (frame number, class, confidence, bounding box)
- Clean, modern, responsive UI

---

## Project Structure

```bash
yolov8-video-detection-app/
├── app.py                  # Main Streamlit web app (full code below)
├── best.pt                 # Your trained YOLOv8 model (required)
├── downloader.py           # helper to download sample images (included below)
├── requirements.txt        # Dependencies
├── README.md               # This file
├── uploads/                # Auto-created: uploaded videos
├── output/                 # Auto-created: results (videos + CSV)
└── .gitignore