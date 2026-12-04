# Long Hair Identification System

## 1. Project Overview
The Long Hair Identification System is a Python-based project that combines face detection, approximate age estimation, a task-based hair-length rule, and a Machine Learning model.

It provides a simple Tkinter GUI where users can upload an image and view the prediction.

## 2. Objectives
- Upload and display a person's image.
- Detect a face in the uploaded image.
- Estimate an approximate age range.
- Allow the user to confirm the actual age.
- Apply the specified hair-length rule for ages 20–30.
- Use a trained ML model for other age groups.

## 3. Technologies Used
- Python
- OpenCV
- Tkinter
- NumPy
- Pandas
- Scikit-learn
- Pillow
- Joblib

## 4. Dataset
The project uses the `gender_classification_v7.csv` dataset.

It contains facial measurement features and gender labels.

## 5. Machine Learning Model
A Random Forest Classifier is trained using facial measurement features.

- Algorithm: Random Forest
- Number of estimators: 100
- Training and testing split: 80:20
- Reported test accuracy: 96%

Note: This accuracy is from the tabular dataset test split. It is not image-recognition accuracy.

## 6. Working Process

1. Upload a person's image.
2. The system detects the face.
3. The age model predicts an approximate age range.
4. The user enters the confirmed age.
5. The user selects Long Hair or Short Hair.
6. For ages 20–30, the project applies its specified task rule:
   - Long Hair → Female
   - Short Hair → Male
7. For other ages, the trained ML model predicts a category using manually entered facial measurements.
8. The result is displayed in the GUI.

## 7. GUI Features
- Image Upload
- Face Detection
- Approximate Age Estimation
- Manual Age Confirmation
- Hair Length Selection
- ML Prediction
- Predict Button
- Reset Button

## 8. Project Files
- `long_hair.py` – Main GUI application
- `train_model.py` – ML model training script
- `gender_classification_v7.csv` – Dataset
- `gender_model.pkl` – Trained ML model
- `age_deploy.prototxt` – Age model configuration
- `age_net.caffemodel` – Age model weights
- `opencv_face_detector.pbtxt` – Face detector configuration
- `opencv_face_detector_uint8.pb` – Face detector weights

## 9. How to Run

1. Install the required Python libraries.
2. Keep all model files in the project folder.
3. Open `long_hair.py` in Python IDLE.
4. Press F5 to run the application.
5. Upload an image and enter the required information.
6. Click Predict to view the result.

## 10. Limitations
- Age detection provides approximate age ranges, not exact ages.
- Actual age must be confirmed manually.
- Hair length is selected manually; it is not automatically detected from the image.
- Facial measurements are entered manually for the ML prediction.
- Hair length does not determine a person's actual gender identity. The hair rule is only a task-specific classification rule.

## 11. Conclusion
The project demonstrates the use of Python, OpenCV, face detection, age estimation, Machine Learning, and GUI development in one application. It provides a basic working prototype for the specified classification task.

## 12. Project Output Screenshots

### Test Case 1: Long Hair
**Input:** Confirmed Age: 26, Hair Length: Long Hair

**Expected Task Output:** Female

![Long Hair Prediction](outputs/long_hair_female.png)

### Test Case 2: Short Hair
**Input:** Confirmed Age: 26, Hair Length: Short Hair

**Expected Task Output:** Male

![Short Hair Prediction](outputs/short_hair_male.png)