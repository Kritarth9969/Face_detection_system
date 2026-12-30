
import cv2

print("Checking available cameras...")

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            print(f"Camera index {i}: WORKING")
            print("Resolution:", frame.shape[1], "x", frame.shape[0])
        else:
            print(f"Camera index {i}: Opened, no frame")

        cap.release()
    else:
        print(f"Camera index {i}: Not available")
