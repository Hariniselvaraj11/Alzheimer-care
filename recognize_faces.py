from datetime import datetime

last_logged = {}

def get_time():
    return datetime.now().strftime("%I:%M %p")

def can_log(event, seconds=60):
    now = datetime.now()
    if event not in last_logged or (now - last_logged[event]).seconds > seconds:
        last_logged[event] = now
        return True
    return False

def log_activity(message):
    with open("activity_log.txt", "a") as f:
        f.write(f"{get_time()} - {message}\n")

import cv2
import numpy as np
import pyttsx3

# Load recognizer and labels
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
label_dict = np.load("labels.npy", allow_pickle=True).item()

# TTS setup
engine = pyttsx3.init()
def speak(text):
    engine.say(text)
    engine.runAndWait()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
print("✅ Face Recognition Started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (200, 200))

        label_id, confidence = recognizer.predict(roi_gray)

        
        if confidence < 80:
            name = label_dict[label_id]

            if can_log(name):
             log_activity(f"{name} visited")

            text = f"This is your {name}"
            color = (0, 255, 0)
            speak(text)
        
        else:
            name = "Unknown"

            if can_log("unknown"):
             log_activity("Unknown person detected")

        
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
