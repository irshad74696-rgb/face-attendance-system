import cv2
import os
import time

os.makedirs("known-faces", exist_ok=True)

name = input("Enter person's name: ")
print("[INFO] Capturing photo in 3 seconds... look at the camera!")
time.sleep(3)

cam = cv2.VideoCapture(0)
ret, frame = cam.read()

if ret:
    path = f"known-faces/{name}.jpg"
    cv2.imwrite(path, frame)
    print(f"[SUCCESS] Face saved for {name}")
else:
    print("[ERROR] Could not access webcam")

cam.release()
