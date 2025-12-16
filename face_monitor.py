# face_monitor.py
import os
import cv2
import pickle
import numpy as np
import threading
import time

DATA_DIR = "dataset"
MODEL_FILE = "trainer.yml"
LABELS_FILE = "labels.pkl"
CAMERA_ID = 0
MIN_FACE_SIZE = (80, 80)
CONFIDENCE_THRESHOLD = 70

monitoring = False
alert_callback = None  # To show alert on Flask frontend

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)

def create_recognizer():
    return cv2.face.LBPHFaceRecognizer_create()

def capture_user(username):
    ensure_dir(DATA_DIR)
    person_dir = os.path.join(DATA_DIR, username)
    ensure_dir(person_dir)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(CAMERA_ID)

    saved = 0
    while saved < 20:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))
            cv2.imwrite(os.path.join(person_dir, f"{saved+1}.jpg"), face_img)
            saved += 1
            cv2.putText(frame, f"Captured {saved}/20", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            time.sleep(0.3)

        cv2.imshow("Capturing face", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    train_model()
    print("✅ Training complete for user:", username)

def train_model():
    images, labels, label_map = [], [], {}
    label_id = 0
    for person in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, person)
        if not os.path.isdir(path): continue
        label_map[label_id] = person
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                images.append(gray)
                labels.append(label_id)
        label_id += 1

    if not images: return
    recognizer = create_recognizer()
    recognizer.train(images, np.array(labels))
    recognizer.write(MODEL_FILE)
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_map, f)

def start_monitor(username):
    global monitoring
    monitoring = True
    threading.Thread(target=recognize_loop, args=(username,), daemon=True).start()

def stop_monitor():
    global monitoring
    monitoring = False

def recognize_loop(username):
    global monitoring, alert_callback
    recognizer = create_recognizer()
    recognizer.read(MODEL_FILE)
    with open(LABELS_FILE, "rb") as f:
        label_map = pickle.load(f)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(CAMERA_ID)

    while monitoring:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)

        for (x, y, w, h) in faces:
            face_img = cv2.resize(gray[y:y+h, x:x+w], (200,200))
            label_id, confidence = recognizer.predict(face_img)

            if confidence < CONFIDENCE_THRESHOLD:
                name = label_map[label_id]
                text = f"{name} ({int(confidence)})"
            else:
                text = "⚠️ Unknown Activity!"
                if alert_callback:
                    alert_callback("⚠️ Improper activity detected!")
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        cv2.imshow("Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
