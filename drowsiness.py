import cv2
import mediapipe as mp
import math

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False)

# EAR function
def eye_aspect_ratio(eye):
    # 6 نقاط: [p1, p2, p3, p4, p5, p6]
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Landmark indices
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]

# Function to process a face crop
def process_face(face_crop):
    rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_face)
    h, w, _ = face_crop.shape
    if output.multi_face_landmarks:
        for landmarks in output.multi_face_landmarks:
            right_eye = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) for i in RIGHT_EYE_IDX]
            left_eye  = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) for i in LEFT_EYE_IDX]
            ear_right = eye_aspect_ratio(right_eye)
            ear_left = eye_aspect_ratio(left_eye)
            ear_avg = (ear_right + ear_left) / 2.0
            state = "Drowsy" if ear_avg < 0.23 else "Awake"
            return ear_avg, state
    return None, "No Face"

