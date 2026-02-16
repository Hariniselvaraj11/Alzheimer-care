import cv2
import os
import numpy as np
from PIL import Image
import pickle

dataset_path = "dataset"
recognizer = cv2.face.LBPHFaceRecognizer_create()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_dict = {}
current_id = 0

for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_path):
        continue

    label_dict[current_id] = person_name

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = Image.open(img_path).convert("L")
        img_np = np.array(img, "uint8")

        detected_faces = face_cascade.detectMultiScale(
            img_np, scaleFactor=1.3, minNeighbors=5
        )

        for (x, y, w, h) in detected_faces:
            if w < 80 or h < 80:
                continue

            face_roi = img_np[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))

            faces.append(face_roi)
            labels.append(current_id)

    current_id += 1

# ❗ Safety check
if len(faces) == 0:
    print("❌ No faces found. Training aborted.")
    exit()

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")

with open("labels.pickle", "wb") as f:
    pickle.dump(label_dict, f)

print("✅ Training completed successfully!")
print(f"👥 Total persons trained: {len(label_dict)}")
print(f"🖼️ Total face samples: {len(faces)}")
