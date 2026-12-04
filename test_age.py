import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

face_model = BASE_DIR / "opencv_face_detector_uint8.pb"
face_config = BASE_DIR / "opencv_face_detector.pbtxt"
age_model = BASE_DIR / "age_net.caffemodel"
age_config = BASE_DIR / "age_deploy.prototxt"

try:
    face_net = cv2.dnn.readNetFromTensorflow(
        str(face_model), str(face_config)
    )

    age_net = cv2.dnn.readNet(
        str(age_model), str(age_config)
    )

    print("FACE DETECTION MODEL LOADED!")
    print("AGE DETECTION MODEL LOADED!")
    print("ALL MODEL FILES WORKING!")

except Exception as e:
    print("ERROR:", e)

input("Press Enter to close...")
