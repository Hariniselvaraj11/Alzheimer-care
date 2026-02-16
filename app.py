from flask import Flask, render_template, request, redirect, url_for, Response
import cv2
import os
import numpy as np
from datetime import datetime
from flask import jsonify   # add this at top with other imports

last_logged = {}
LOG_INTERVAL = 5  # seconds
from datetime import datetime, timedelta


app = Flask(__name__)

DATASET_PATH = "dataset"
os.makedirs(DATASET_PATH, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ✅ SAFE LBPH CREATION
def create_recognizer():
    if not hasattr(cv2, "face"):
        return None
    return cv2.face.LBPHFaceRecognizer_create()

# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        person_path = os.path.join(DATASET_PATH, name)
        os.makedirs(person_path, exist_ok=True)
        return redirect(url_for("capture", name=name))
    return render_template("register.html")

# ---------------- LIVE CAPTURE ----------------
@app.route("/capture/<name>")
def capture(name):
    return render_template("capture.html", name=name)

def capture_frames(name):
    cam = cv2.VideoCapture(0)
    count = 0
    person_path = os.path.join(DATASET_PATH, name)

    while True:
        success, frame = cam.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            if w < 80 or h < 80:
                continue

            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (200, 200))

            count += 1
            cv2.imwrite(f"{person_path}/{count}.jpg", roi)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"Captured: {count}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

        if count >= 30:
            break

    cam.release()

@app.route("/capture_feed/<name>")
def capture_feed(name):
    return Response(capture_frames(name),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ---------------- TRAIN ----------------
@app.route("/train")
def train():
    recognizer = create_recognizer()
    if recognizer is None:
        return "❌ OpenCV contrib not installed (cv2.face missing)"

    faces, labels = [], []
    label_dict = {}
    label_id = 0

    for person in os.listdir(DATASET_PATH):
        person_path = os.path.join(DATASET_PATH, person)
        if not os.path.isdir(person_path):
            continue

        images = os.listdir(person_path)
        if len(images) < 10:
            continue

        label_dict[label_id] = person

        for img in images:
            img_path = os.path.join(person_path, img)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            faces.append(gray)
            labels.append(label_id)

        label_id += 1

    if len(faces) < 2:
        return "❌ Not enough face data"

    recognizer.train(faces, np.array(labels))
    recognizer.save("trainer.yml")
    np.save("labels.npy", label_dict)

    return redirect(url_for("recognize"))

# ---------------- RECOGNIZE ----------------
def recognize_frames():
    cam = cv2.VideoCapture(0)

    if not os.path.exists("trainer.yml"):
        return

    recognizer = create_recognizer()
    if recognizer is None:
        return

    recognizer.read("trainer.yml")
    label_dict = np.load("labels.npy", allow_pickle=True).item()

    while True:
        success, frame = cam.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            if w < 80 or h < 80:
                continue

            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (200, 200))

            label, conf = recognizer.predict(roi)

            if conf < 55 and label in label_dict:
                name = label_dict[label]
                color = (0, 255, 0)

                # ✅ ACTIVITY LOG
                with open("activity_log.txt", "a") as f:
                    f.write(f"{datetime.now()} - {name} recognized\n")
            else:
                name = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

    cam.release()

@app.route("/video_feed")
def video_feed():
    return Response(recognize_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/recognize")
def recognize():
    return render_template("recognize.html")

@app.route("/activity")
def activity():
    logs = []
    seen = set()
    valid_lines = []

    cutoff_date = datetime.now() - timedelta(days=30)

    if os.path.exists("activity_log.txt"):
        with open("activity_log.txt", "r") as f:
            raw_logs = f.readlines()

        for line in raw_logs:
            try:
                time_part, text_part = line.split(" - ", 1)

                # Handle timestamps with microseconds
                if "." in time_part:
                    time_part_clean = time_part.split(".")[0]
                else:
                    time_part_clean = time_part

                # Try parsing date
                log_time = datetime.fromisoformat(time_part_clean)

                # ❌ Skip old logs
                if log_time < cutoff_date:
                    continue

                # ✅ Keep valid log
                valid_lines.append(line)

            except:
                continue

        # Rewrite file with only last 30 days logs
        with open("activity_log.txt", "w") as f:
            f.writelines(valid_lines)

        # ---- DISPLAY CLEAN LOG (1 per person per minute) ----
        for line in reversed(valid_lines):
            try:
                time_part, text_part = line.split(" - ", 1)

                if "." in time_part:
                    time_part = time_part.split(".")[0]

                if time_part.count(":") >= 2:
                    parts = time_part.split(":")
                    time_part = parts[0] + ":" + parts[1]

                name = text_part.replace("recognized", "").strip()
                key = f"{name}_{time_part}"

                if key in seen:
                    continue

                seen.add(key)
                logs.append(f"{time_part} - {name} recognized")

            except:
                continue

    return render_template("activity.html", logs=logs)

@app.route("/chatbot")
def chatbot_page():
    return render_template("chatbot.html")


from flask import jsonify   # make sure this is in top imports

@app.route("/get_response", methods=["POST"])
def chatbot_response():
    user_message = request.form.get("message")

    if not user_message:
        return jsonify({"response": "Please type something."})

    bot_reply = get_bot_response(user_message)

    return jsonify({"response": bot_reply})


# ---------------- RUN ----------------


# ---------------- CHATBOT ----------------
def get_bot_response(user_input):
    user_input = user_input.lower()

    if "hi" in user_input or "hello" in user_input:
        return "Hello 👋 I am your Alzheimer Support Assistant. How can I help you today?"

    elif "alzheimer" in user_input:
        return "Alzheimer's disease is a brain disorder that slowly destroys memory and thinking skills."

    elif "symptom" in user_input:
        return "Common symptoms include memory loss, confusion, mood changes, and difficulty speaking."

    elif "memory" in user_input:
        return "Memory loss is one of the earliest and most common signs of Alzheimer's."

    elif "treatment" in user_input:
        return "There is no permanent cure, but medications and therapy can help manage symptoms."

    elif "prevent" in user_input:
        return "Regular exercise, healthy diet, brain activities, and social interaction may reduce risk."

    elif "bye" in user_input:
        return "Goodbye 👋 Stay healthy!"

    else:
        return "Please ask Alzheimer-related questions like symptoms, memory, treatment, or prevention."
if __name__ == "__main__":
    app.run(debug=True)