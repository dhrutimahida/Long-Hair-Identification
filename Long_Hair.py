
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import pandas as pd
import joblib
import cv2

BASE_DIR = Path(__file__).resolve().parent

# Load ML model
model = joblib.load(BASE_DIR / "gender_model.pkl")

# Load face and age models
face_net = cv2.dnn.readNetFromTensorflow(
    str(BASE_DIR / "opencv_face_detector_uint8.pb"),
    str(BASE_DIR / "opencv_face_detector.pbtxt")
)

age_net = cv2.dnn.readNet(
    str(BASE_DIR / "age_net.caffemodel"),
    str(BASE_DIR / "age_deploy.prototxt")
)

AGE_LABELS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]

selected_image = None
image_path = None


def upload_image():
    global selected_image, image_path

    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if not path:
        return

    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((350, 220))

        selected_image = ImageTk.PhotoImage(img)
        image_label.config(image=selected_image, text="")

        image_path = path
        age_label.config(text="Detected Age Range: Not detected")
        result_label.config(text="Result will appear here")
        status_label.config(text="Image uploaded successfully!")

    except Exception as e:
        messagebox.showerror("Image Error", str(e))


def detect_age(path):
    image = cv2.imread(path)

    if image is None:
        raise ValueError("Unable to read image.")

    height, width = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image, 1.0, (300, 300),
        (104, 177, 123), swapRB=False
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    best_face = None
    best_confidence = 0

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.70 and confidence > best_confidence:
            box = detections[0, 0, i, 3:7] * [
                width, height, width, height
            ]

            x1, y1, x2, y2 = box.astype(int)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 > x1 and y2 > y1:
                best_face = image[y1:y2, x1:x2]
                best_confidence = confidence

    if best_face is None:
        raise ValueError("No clear face detected. Try another image.")

    age_blob = cv2.dnn.blobFromImage(
        best_face,
        1.0,
        (227, 227),
        (78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )

    age_net.setInput(age_blob)
    predictions = age_net.forward()

    index = predictions[0].argmax()

    return AGE_LABELS[index]


def predict():
    if image_path is None:
        messagebox.showwarning("Warning", "Upload an image first!")
        return

    try:
        # Automatic approximate age detection
        age_range = detect_age(image_path)
        age_label.config(text="Detected Age Range: " + age_range)

        # Manually confirmed age
        age = int(age_entry.get())

        if age < 1 or age > 100:
            raise ValueError("Enter a valid age between 1 and 100.")

        hair = hair_var.get()

        if hair not in ["Long Hair", "Short Hair"]:
            raise ValueError("Please select hair length.")

        # Task-specific rule for age 20 to 30
        if 20 <= age <= 30:

            if hair == "Long Hair":
                prediction = "Female"
            else:
                prediction = "Male"

            method = "Task-based Hair Rule"

        else:
            # ML model for other ages
            values = []

            for i, entry in enumerate(feature_entries):
                value = float(entry.get())

                if i < 2 and value <= 0:
                    raise ValueError("Measurements must be positive.")

                if i >= 2 and value not in [0, 1]:
                    raise ValueError("Last four features must be 0 or 1.")

                values.append(value)

            columns = [
                "forehead_width_cm",
                "forehead_height_cm",
                "nose_wide",
                "nose_long",
                "lips_thin",
                "distance_nose_to_lip_long"
            ]

            sample = pd.DataFrame([values], columns=columns)
            prediction = model.predict(sample)[0]

            method = "Trained ML Model"

        result_label.config(
            text=(
                "PREDICTION RESULT\n\n"
                f"Confirmed Age: {age}\n"
                f"Estimated Age Range: {age_range}\n"
                f"Hair Length: {hair}\n"
                f"Predicted Category: {prediction}\n"
                f"Method: {method}"
            )
        )

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))

    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


def reset():
    global selected_image, image_path

    selected_image = None
    image_path = None

    image_label.config(image="", text="Upload Person Image")
    age_label.config(text="Detected Age Range: Not detected")
    age_entry.delete(0, tk.END)
    hair_var.set("Select Hair Length")

    for entry in feature_entries:
        entry.delete(0, tk.END)

    result_label.config(text="Result will appear here")
    status_label.config(text="No image selected")


# GUI
root = tk.Tk()
root.title("Long Hair Identification System")
root.geometry("750x1000")
root.configure(bg="#eaf2f8")

tk.Label(
    root,
    text="LONG HAIR IDENTIFICATION",
    font=("Arial", 21, "bold"),
    bg="#eaf2f8",
    fg="#1f3a5f"
).pack(pady=12)

image_label = tk.Label(
    root,
    text="Upload Person Image",
    bg="white",
    width=40,
    height=10
)
image_label.pack(pady=8)

tk.Button(
    root,
    text="Upload Image",
    command=upload_image,
    bg="#3498db",
    fg="white",
    font=("Arial", 11, "bold")
).pack(pady=5)

status_label = tk.Label(
    root, text="No image selected", bg="#eaf2f8"
)
status_label.pack()

age_label = tk.Label(
    root,
    text="Detected Age Range: Not detected",
    font=("Arial", 12, "bold"),
    bg="#eaf2f8"
)
age_label.pack(pady=8)

tk.Label(
    root,
    text="Confirm Actual Age:",
    font=("Arial", 11, "bold"),
    bg="#eaf2f8"
).pack(pady=5)

age_entry = tk.Entry(root, font=("Arial", 11))
age_entry.pack()

tk.Label(
    root,
    text="Select Hair Length:",
    bg="#eaf2f8"
).pack(pady=5)

hair_var = tk.StringVar(value="Select Hair Length")

tk.OptionMenu(
    root, hair_var, "Long Hair", "Short Hair"
).pack()

tk.Label(
    root,
    text="Facial Measurements (for other ages)",
    font=("Arial", 12, "bold"),
    bg="#eaf2f8"
).pack(pady=10)

feature_names = [
    "Forehead Width (cm)",
    "Forehead Height (cm)",
    "Nose Wide (0 or 1)",
    "Nose Long (0 or 1)",
    "Lips Thin (0 or 1)",
    "Distance Nose to Lip Long (0 or 1)"
]

feature_entries = []

for name in feature_names:
    tk.Label(root, text=name, bg="#eaf2f8").pack()

    entry = tk.Entry(root, font=("Arial", 10))
    entry.pack(pady=2)

    feature_entries.append(entry)

button_frame = tk.Frame(root, bg="#eaf2f8")
button_frame.pack(pady=15)

tk.Button(
    button_frame,
    text="PREDICT",
    command=predict,
    bg="#2ecc71",
    font=("Arial", 12, "bold"),
    width=15
).grid(row=0, column=0, padx=8)

tk.Button(
    button_frame,
    text="RESET",
    command=reset,
    bg="#e67e22",
    fg="white",
    font=("Arial", 12, "bold"),
    width=15
).grid(row=0, column=1, padx=8)

result_label = tk.Label(
    root,
    text="Result will appear here",
    bg="white",
    fg="#1f3a5f",
    font=("Arial", 12, "bold"),
    width=55,
    height=7,
    justify="center"
)
result_label.pack(pady=10)

root.mainloop()
