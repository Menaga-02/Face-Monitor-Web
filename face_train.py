import os
import cv2
import pickle
import numpy as np

# Configuration
DATA_DIR = "dataset"
MODEL_FILE = "trainer.yml"
LABELS_FILE = "labels.pkl"
IMAGES_PER_PERSON = 20
MIN_FACE_SIZE = (80, 80)
CONFIDENCE_THRESHOLD = 70


# ---------- Utilities ----------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def create_recognizer():
    """Safely create an LBPH face recognizer"""
    if hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        return cv2.face.LBPHFaceRecognizer_create()
    try:
        return cv2.face.createLBPHFaceRecognizer()
    except Exception:
        raise RuntimeError(
            "LBPH recognizer not available. Please install opencv-contrib-python:\n"
            "    pip install opencv-contrib-python"
        )


# ---------- Capture Function ----------
def capture(username):
    """
    Capture face images for a given username.
    Saves up to IMAGES_PER_PERSON images in dataset/<username>/
    """
    ensure_dir(DATA_DIR)
    user_dir = os.path.join(DATA_DIR, username)
    ensure_dir(user_dir)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        print("Error loading Haar cascade.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    saved = len(
        [f for f in os.listdir(user_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    print(f"[INFO] Capturing faces for '{username}'... Already saved: {saved}")

    while saved < IMAGES_PER_PERSON:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Images: {saved}/{IMAGES_PER_PERSON}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.imshow("Face Capture - Press 's' to save", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            print("Capture cancelled by user.")
            break
        if key == ord("s") or key == 32:
            if len(faces) == 0:
                print("No face detected. Try again.")
                continue
            x, y, w, h = faces[0]
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (200, 200))
            filename = os.path.join(user_dir, f"{saved + 1}.jpg")
            cv2.imwrite(filename, face_img)
            saved += 1
            print(f"Saved {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Capture complete.")


# ---------- Training Function ----------
def train():
    """
    Train LBPH face recognizer on all datasets.
    Saves model as trainer.yml and label map as labels.pkl
    """
    if not os.path.exists(DATA_DIR):
        print("Dataset not found.")
        return

    images = []
    labels = []
    label_map = {}
    current_label = 0

    for user_name in sorted(os.listdir(DATA_DIR)):
        user_dir = os.path.join(DATA_DIR, user_name)
        if not os.path.isdir(user_dir):
            continue
        label_map[current_label] = user_name
        for img_name in os.listdir(user_dir):
            if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            path = os.path.join(user_dir, img_name)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (200, 200))
            images.append(img)
            labels.append(current_label)
        current_label += 1

    if len(images) == 0:
        print("No images found for training.")
        return

    recognizer = create_recognizer()
    recognizer.train(images, np.array(labels))
    recognizer.write(MODEL_FILE)

    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_map, f)

    print(f"[INFO] Training complete.")
    print(f"→ Model saved as {MODEL_FILE}")
    print(f"→ Labels saved as {LABELS_FILE}")


# ---------- Recognition Function ----------
def recognize_live():
    """
    Live recognition from webcam using trained model.
    """
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("Model or labels not found. Train first.")
        return

    with open(LABELS_FILE, "rb") as f:
        label_map = pickle.load(f)

    recognizer = create_recognizer()
    recognizer.read(MODEL_FILE)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    print("[INFO] Live recognition started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)

        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face_img, (200, 200))
            label_id, confidence = recognizer.predict(face_resized)

            if confidence < CONFIDENCE_THRESHOLD and label_id in label_map:
                name = label_map[label_id]
                text = f"{name} ({int(confidence)})"
                color = (0, 255, 0)
            else:
                text = f"Unknown ({int(confidence)})"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Live Recognition", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Recognition stopped.")
