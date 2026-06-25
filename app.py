import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from ultralytics import YOLO
import av
import cv2

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="AI Road Object Detection",
    page_icon="🚦",
    layout="centered"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 3rem;
    font-weight: bold;
    color: white;
}

.subtitle {
    text-align: center;
    color: #B0B0B0;
    font-size: 1rem;
    margin-bottom: 20px;
}

.metric-container {
    background-color: #1E1E1E;
    padding: 10px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    '<div class="title">🚦 AI Road Object Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Real-Time Vehicle & Pedestrian Detection using YOLOv8</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")  # Better quality than yolov8n

model = load_model()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("⚙️ Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=1.00,
    value=0.40,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.success("Model Loaded Successfully")

st.sidebar.markdown("""
### Detectable Objects

🚗 Cars  
🚌 Buses  
🚚 Trucks  
🏍 Motorcycles  
🚲 Bicycles  
🚶 Pedestrians  
🚦 Traffic Lights  
🛑 Stop Signs
""")

# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "YOLOv8s")

with col2:
    st.metric("Video", "720p")

with col3:
    st.metric("Status", "Live")

st.markdown("---")

# --------------------------------------------------
# VIDEO PROCESSOR
# --------------------------------------------------
class VideoProcessor(VideoProcessorBase):

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        # Resize for better display quality
      img = cv2.resize(img, (1280, 720))

        results = model.predict(
            img,
            conf=confidence,
            verbose=False
        )

        annotated_frame = results[0].plot()

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

# --------------------------------------------------
# LIVE CAMERA
# --------------------------------------------------
st.subheader("📹 Live Camera Feed")

left, center, right = st.columns([1, 4, 1])

with center:
    webrtc_streamer(
        key="road-detection",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        }
    )

st.markdown("---")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown(
    """
    <center>
        <h4>🚀 Powered by YOLOv8 + Streamlit + OpenCV</h4>
        <p>Real-Time Road Safety Monitoring System</p>
    </center>
    """,
    unsafe_allow_html=True
)
