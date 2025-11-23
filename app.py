import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import os
import pandas as pd
import time
import torch

# --------------------------- #
# Streamlit UI Configuration
# --------------------------- #
st.set_page_config(page_title="🎯 Video Object Detection", layout="wide")
st.title("🎥 Video Object Detection with YOLOv8")
st.markdown("""
Upload a video and this app will:
- Detect objects frame-by-frame using **YOLOv8**
- Draw bounding boxes on detected objects
- Generate a **CSV report** for all detections  
""")

# --------------------------- #
# Session state (persistent data)
# --------------------------- #
if "csv_path" not in st.session_state:
    st.session_state.csv_path = None
if "video_path" not in st.session_state:
    st.session_state.video_path = None
if "df" not in st.session_state:
    st.session_state.df = None

# --------------------------- #
# File Upload
# --------------------------- #
uploaded_file = st.file_uploader(
    "📂 Upload a video file (mp4, avi, mov, mkv)",
    type=["mp4", "avi", "mov", "mkv"]
)

# --------------------------- #
# Sidebar - Configuration
# --------------------------- #
st.sidebar.header("⚙️ Detection Settings")
sample_rate = st.sidebar.number_input("Process every Nth frame", 1, 60, 2)
conf_thresh = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25)
device_option = st.sidebar.selectbox("Select device", ["Auto", "CPU", "GPU"])

# Device setup
if device_option == "GPU":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        st.sidebar.warning("⚠️ GPU not available, falling back to CPU.")
elif device_option == "CPU":
    device = "cpu"
else:
    device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------- #
# Detection Section
# --------------------------- #
if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1])
    tfile.write(uploaded_file.read())
    input_path = tfile.name

    st.video(input_path)

    if st.button("🚀 Start Detection", use_container_width=True):
        try:
            st.session_state.csv_path = None
            st.session_state.video_path = None
            st.session_state.df = None

            progress_text = st.empty()
            progress_bar = st.progress(0)
            st.info(f"Loading YOLO model on **{device.upper()}**...")

            # Load YOLO model
            model = YOLO(r"E:\Object Detection\best.pt")
            model.to(device)

            cap = cv2.VideoCapture(input_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            # Output paths
            output_video_path = os.path.join(tempfile.gettempdir(), f"annotated_{int(time.time())}.mp4")
            csv_output_path = os.path.join(tempfile.gettempdir(), f"report_{int(time.time())}.csv")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

            frame_idx = 0
            processed_frames = 0
            detections = []

            st.info("Processing video... please wait ⏳")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                if frame_idx % sample_rate != 0:
                    out_writer.write(frame)
                    continue

                results = model(frame, verbose=False, conf=conf_thresh, device=device)
                boxes = results[0].boxes
                names = model.names

                for box in boxes:
                    conf = float(box.conf)
                    cls_id = int(box.cls)
                    label = names.get(cls_id, str(cls_id))
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    detections.append({
                        "frame": frame_idx,
                        "object": label,
                        "confidence": round(conf, 3),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    })

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                out_writer.write(frame)

                processed_frames += 1
                percent_complete = int((processed_frames / (total_frames / sample_rate)) * 100)
                progress_bar.progress(min(100, percent_complete))
                progress_text.text(f"Processing frame {frame_idx}/{total_frames}")

            cap.release()
            out_writer.release()

            # Save CSV
            df = pd.DataFrame(detections)
            df.to_csv(csv_output_path, index=False)

            # Store results persistently
            st.session_state.csv_path = csv_output_path
            st.session_state.video_path = output_video_path
            st.session_state.df = df

            st.success("✅ Detection Complete!")
            st.dataframe(df.head(100))
            st.video(output_video_path)

        except Exception as e:
            st.error(f"❌ Error during detection: {e}")
        finally:
            try:
                os.unlink(input_path)
            except:
                pass

# --------------------------- #
# Persistent Downloads Section
# --------------------------- #
if st.session_state.csv_path and st.session_state.video_path:
    st.markdown("### 📥 Download Results")
    col1, col2 = st.columns(2)

    with col1:
        with open(st.session_state.csv_path, "rb") as f:
            st.download_button(
                label="📊 Download CSV Report",
                data=f,
                file_name="detection_report.csv",
                mime="text/csv",
                use_container_width=True,
                key="csv_download"
            )

    with col2:
        with open(st.session_state.video_path, "rb") as f:
            st.download_button(
                label="🎞️ Download Annotated Video",
                data=f,
                file_name="annotated_video.mp4",
                mime="video/mp4",
                use_container_width=True,
                key="video_download"
            )
