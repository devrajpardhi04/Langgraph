import cv2
import numpy as np
from deepface import DeepFace
import uuid
import os

# --- Face Extraction ---
def extract_face(image_or_path):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # Load image from path or array
    img = cv2.imread(image_or_path) if isinstance(image_or_path, str) else image_or_path.copy()
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return None
    (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    pad = 20
    return img[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]

# --- Selfie Capture ---
def capture_selfie(name):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Webcam not accessible.")
    print(f"\n{name}, press SPACE to capture your selfie.", flush=True)
    captured = None
    while True:
        ret, frame = cap.read()
        if not ret:
            raise Exception("Failed to read from camera.")
        cv2.imshow("Selfie Capture", frame)
        key = cv2.waitKey(1)
        if key == 32:  # SPACE
            captured = frame.copy()
            break
        elif key == 27:  # ESC
            cap.release()
            cv2.destroyAllWindows()
            raise Exception("Capture cancelled.")
    cap.release()
    cv2.destroyAllWindows()
    return captured

# --- Save Face to Temporary File ---
def save_temp_face_image(image):
    path = f"temp/face_{uuid.uuid4().hex}.jpg"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, image)
    return path

# --- DeepFace Verification ---
def verify_faces(id_face, selfie_face):
    try:
        # Save both images temporarily
        id_path = save_temp_face_image(id_face)
        selfie_path = save_temp_face_image(selfie_face)

        result = DeepFace.verify(
            img1_path=id_path,
            img2_path=selfie_path,
            model_name="ArcFace",
            enforce_detection=True,
            detector_backend="retinaface"
        )
        return result.get("verified", False), None
    except Exception as e:
        return False, str(e)
