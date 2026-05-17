import cv2
import pandas as pd
import os
from datetime import datetime
from deepface import DeepFace
import time

known_faces_dir = "known-faces"
marked_today = set()

print("[INFO] Attendance system running. Press CTRL+C to stop.")
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        print("[ERROR] Cannot read from webcam")
        break

    cv2.imwrite("temp_frame.jpg", frame)

    try:
        for file in os.listdir(known_faces_dir):
            if file.endswith(".jpg") or file.endswith(".png"):
                known_path = os.path.join(known_faces_dir, file)
                result = DeepFace.verify("temp_frame.jpg", known_path,
                                         enforce_detection=False)

                if result["verified"]:
                    name = os.path.splitext(file)[0]

                    if name not in marked_today:
                        marked_today.add(name)
                        now = datetime.now()
                        date = now.strftime("%Y-%m-%d")
                        time_str = now.strftime("%H:%M:%S")

                        df = pd.DataFrame([[name, date, time_str]],
                                          columns=["Name", "Date", "Time"])
                        file_exists = os.path.exists("attendance.csv")
                        df.to_csv("attendance.csv", mode="a",
                                  header=not file_exists, index=False)
                        print(f"[MARKED] {name} at {time_str}")
                    else:
                        print(f"[ALREADY MARKED] {name}")

    except Exception as e:
        pass

    time.sleep(2)

cam.release()
if os.path.exists("temp_frame.jpg"):
    os.remove("temp_frame.jpg")
print("[DONE] Attendance saved to attendance.csv")
