import cv2
import os
import sys

# Take name as argument (e.g., python capture_face.py elakkiya)
if len(sys.argv) < 2:
    print("Usage: python capture_face.py <person_name>")
    sys.exit()

person_name = sys.argv[1]
dataset_path = "dataset"
person_path = os.path.join(dataset_path, person_name)

# Create subfolder if not exists
if not os.path.exists(person_path):
    os.makedirs(person_path)

# Open camera
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face = gray[y:y+h, x:x+w]
        file_name = os.path.join(person_path, f"{count}.jpg")
        cv2.imwrite(file_name, face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Capturing Faces", frame)

    if cv2.waitKey(1) == 27 or count >= 50:  # ESC key or 50 images
        break

cap.release()
cv2.destroyAllWindows()
print(f"Saved {count} images to {person_path}")
