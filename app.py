import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = "best.pt"  # hasil training dari Colab (taruh sejajar dengan app.py)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

st.set_page_config(page_title="Smart Crowd Monitoring", page_icon="👥", layout="wide")
st.title("👥 Smart Crowd Monitoring")
st.caption("People counting & crowd density — YOLO11s fine-tuned CrowdHuman")


# ---------- Sidebar: parameter ----------
st.sidebar.header("Parameter")
CONFIDENCE = st.sidebar.slider("Confidence", 0.05, 0.9, 0.18, 0.01)
IMAGE_SIZE = st.sidebar.select_slider("Image size", options=[640, 960, 1280], value=960)
FRAME_SKIP = st.sidebar.number_input("Frame skip (video)", 1, 30, 1)
st.sidebar.subheader("Ambang kepadatan")
T_SEPI = st.sidebar.number_input("SEPI ≤", 0, 500, 5)
T_NORMAL = st.sidebar.number_input("NORMAL ≤", 0, 500, 15)
T_PADAT = st.sidebar.number_input("PADAT ≤", 0, 500, 25)


def density_label(count: int) -> str:
    if count <= T_SEPI:
        return "SEPI"
    if count <= T_NORMAL:
        return "NORMAL"
    if count <= T_PADAT:
        return "PADAT"
    return "SANGAT PADAT"


@st.cache_resource(show_spinner="Memuat model...")
def load_model_cached():
    return YOLO(MODEL_PATH)


def draw_overlay(img, count, status):
    cv2.rectangle(img, (10, 10), (390, 105), (20, 20, 20), -1)
    cv2.putText(img, f"PEOPLE COUNT: {count}", (22, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img, f"DENSITY: {status}", (22, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)


def draw_boxes(img, result, with_id=False):
    count = 0
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        ids = result.boxes.id if with_id else None
        track_ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(boxes)
        for (x1, y1, x2, y2), tid in zip(boxes, track_ids):
            count += 1
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"Person ID: {tid}" if tid is not None else "Person"
            cv2.putText(img, label, (x1, max(25, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
    return count


def process_image(path: str):
    model = load_model_cached()
    frame = cv2.imread(path)
    if frame is None:
        raise ValueError("Foto tidak dapat dibaca.")
    result = model.predict(frame, classes=[0], conf=CONFIDENCE,
                           imgsz=IMAGE_SIZE, verbose=False)[0]
    annotated = frame.copy()
    count = draw_boxes(annotated, result)
    status = density_label(count)
    draw_overlay(annotated, count, status)
    df = pd.DataFrame([{"frame": 1, "time_seconds": 0,
                        "people_count": count, "density": status}])
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), annotated, df


def to_browser_mp4(src: str, dst: str) -> str:
    """mp4v dari OpenCV tidak bisa diputar di browser -> re-encode ke H.264."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-y", "-i", src, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst],
            check=True, capture_output=True,
        )
        return dst
    except Exception:
        return src  # fallback: tetap bisa di-download


def process_video(path: str, workdir: str, progress):
    # Model baru per video supaya state ByteTrack tidak tercampur antar sesi
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Video tidak dapat dibuka.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    raw_out = str(Path(workdir) / "raw.mp4")
    writer = cv2.VideoWriter(raw_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    log, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % FRAME_SKIP != 0:
            writer.write(frame)
            continue

        result = model.track(frame, persist=True, classes=[0], conf=CONFIDENCE,
                             imgsz=IMAGE_SIZE, tracker="bytetrack.yaml",
                             verbose=False)[0]
        annotated = frame.copy()
        count = draw_boxes(annotated, result, with_id=True)
        status = density_label(count)
        draw_overlay(annotated, count, status)
        writer.write(annotated)
        log.append({"frame": idx, "time_seconds": round((idx - 1) / fps, 2),
                    "people_count": count, "density": status})

        if total > 0 and idx % 5 == 0:
            progress.progress(min(idx / total, 1.0), text=f"Frame {idx}/{total}")

    cap.release()
    writer.release()
    progress.progress(1.0, text="Selesai, menyiapkan video...")
    final = to_browser_mp4(raw_out, str(Path(workdir) / "hasil.mp4"))
    return final, pd.DataFrame(log)


# ---------- UI utama ----------
if not Path(MODEL_PATH).exists():
    st.error(f"File `{MODEL_PATH}` tidak ditemukan. Salin best.pt dari Google Drive "
             "(MyDrive/SmartCrowd/best.pt) ke folder yang sama dengan app.py.")
    st.stop()

uploaded = st.file_uploader(
    "Upload foto atau video",
    type=[e.strip(".") for e in IMAGE_EXTS | VIDEO_EXTS],
)

if uploaded:
    ext = Path(uploaded.name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        src = str(Path(tmp) / f"input{ext}")
        Path(src).write_bytes(uploaded.getbuffer())

        if st.button("Mulai deteksi", type="primary"):
            if ext in IMAGE_EXTS:
                with st.spinner("Mendeteksi..."):
                    rgb, bgr, df = process_image(src)
                st.image(rgb, caption="Hasil deteksi", use_container_width=True)
                ok, buf = cv2.imencode(".jpg", bgr)
                st.download_button("Download hasil (JPG)", buf.tobytes(),
                                   "hasil_people_counting.jpg", "image/jpeg")
            else:
                bar = st.progress(0.0, text="Memproses video...")
                out_path, df = process_video(src, tmp, bar)
                video_bytes = Path(out_path).read_bytes()
                st.video(video_bytes)
                st.download_button("Download hasil (MP4)", video_bytes,
                                   "hasil_people_counting.mp4", "video/mp4")

            # Ringkasan
            c1, c2, c3 = st.columns(3)
            c1.metric("Rata-rata orang", round(df["people_count"].mean(), 2))
            c2.metric("Maksimum", int(df["people_count"].max()))
            c3.metric("Status dominan", df["density"].mode().iat[0])

            if len(df) > 1:
                st.subheader("Grafik people counting")
                st.line_chart(df.set_index("time_seconds")["people_count"])
            st.dataframe(df, use_container_width=True)
            st.download_button("Download log (CSV)", df.to_csv(index=False),
                               "log_kepadatan.csv", "text/csv")
