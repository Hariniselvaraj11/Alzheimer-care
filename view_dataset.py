import os
import numpy as np
import cv2

dataset_folder = "dataset"

# Loop through all people in dataset
for person_name in os.listdir(dataset_folder):
    person_folder = os.path.join(dataset_folder, person_name)
    if os.path.isdir(person_folder):
        npy_files = [f for f in os.listdir(person_folder) if f.endswith(".npy")]
        for npy_file in npy_files:
            npy_path = os.path.join(person_folder, npy_file)
            photos = np.load(npy_path, allow_pickle=True)
            print(f"Showing photos for {person_name}")

            for i, photo in enumerate(photos):
                cv2.imshow(f"{person_name} - {i+1}", photo)
                cv2.waitKey(0)  # press any key to see next photo
                cv2.destroyAllWindows()
