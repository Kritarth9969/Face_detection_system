
import cv2

cameras = {}

for i in [0, 1]:
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        cameras[i] = cap
        print(f"Camera {i} opened")

while True:
    for i, cap in cameras.items():
        ret, frame = cap.read()

        if ret:
            cv2.imshow(f"Camera Index {i}", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

for cap in cameras.values():
    cap.release()

cv2.destroyAllWindows()
