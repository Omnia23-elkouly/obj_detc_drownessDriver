import cv2
import mediapipe as mp
import math
import streamlit as st
from PIL import Image
import numpy as np

# ----------------------------
# إعدادات الصفحة
# ----------------------------
st.set_page_config(page_title="🚗 Fantasy Car Dashboard", layout="wide")

# ----------------------------
# CSS للواجهة Dark Neon
# ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');

[data-testid="stAppViewContainer"] {
    background-color: #000000 !important;
}

.card {
    background: rgba(30, 30, 30, 0.7) !important;
    padding: 20px !important;
    border-radius: 15px !important;
    margin-bottom: 15px !important;
    box-shadow: 0 0 20px rgba(0,255,255,0.5) !important;
}

h1, h2, h3, p {
    color: #00FFFF !important;
    font-family: 'Roboto', sans-serif !important;
}

.stButton>button {
    background-color: #FF00FF !important;
    color: white !important;
    height:3em !important;
    width:10em !important;
    border-radius:10px !important;
    border:none !important;
    font-size:16px !important;
    font-weight:bold !important;
    box-shadow: 0 4px 15px rgba(255,0,255,0.6) !important;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# إعدادات Face Mesh
# ----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)
mp_drawing = mp.solutions.drawing_utils

RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(eye):
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def process_face(frame):
    rgb_face = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_face)
    h, w, _ = frame.shape
    if output.multi_face_landmarks:
        landmarks = output.multi_face_landmarks[0]

        # نقاط العين فقط
        right_eye = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) for i in RIGHT_EYE_IDX]
        left_eye  = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) for i in LEFT_EYE_IDX]

        for x, y in right_eye + left_eye:
            cv2.circle(frame, (x, y), 4, (0,255,255), -1)  # Neon Yellow

        # مستطيل الوجه
        x_coords = [int(landmarks.landmark[i].x * w) for i in range(468)]
        y_coords = [int(landmarks.landmark[i].y * h) for i in range(468)]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255,0,0), 2)  # Blue rectangle

        # حساب EAR
        ear_right = eye_aspect_ratio(right_eye)
        ear_left = eye_aspect_ratio(left_eye)
        ear_avg = (ear_right + ear_left)/2.0
        state = "Drowsy" if ear_avg < 0.23 else "Awake"

        return frame, ear_right, ear_left, state
    return frame, None, None, "No Face Detected"

# ----------------------------
# واجهة Streamlit
# ----------------------------
st.title("🚗 Fantasy Car Dashboard - Drowsiness Detection")

uploaded_file = st.file_uploader("Upload a driver image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    frame, ear_r, ear_l, state = process_face(frame)

    cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2image)

    # تقسيم الصفحة
    col1, col2 = st.columns([2,1])

    with col1:
        st.image(img, caption="Driver Image", use_container_width=True)

    with col2:
        st.markdown('<div class="card"><h3>Driver Status</h3>', unsafe_allow_html=True)
        # ألوان ديناميكية حسب الحالة
        if state == "Drowsy":
            st.markdown(f"<h2 style='color:#FF0000; text-shadow: 0 0 10px #FF0000;'>⚠️ {state}</h2>", unsafe_allow_html=True)
        elif state == "Awake":
            st.markdown(f"<h2 style='color:#00FF00; text-shadow: 0 0 10px #00FF00;'>✅ {state}</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 style='color:gray'>{state}</h2>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card"><h3>EAR Values</h3>', unsafe_allow_html=True)
        if ear_r is not None:
            st.markdown(f"<p>Right Eye EAR: {ear_r:.2f}</p>", unsafe_allow_html=True)
            st.markdown(f"<p>Left Eye EAR: {ear_l:.2f}</p>", unsafe_allow_html=True)
        else:
            st.markdown("<p>No face detected</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
