
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(BASE_DIR / "gender_classification_v7.csv")
data = data.sample(n=500, random_state=42)

# Hair feature excluded so prediction ignores hair length
X = data.drop(["gender", "long_hair"], axis=1)
y = data["gender"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MODEL TRAINED SUCCESSFULLY!")
print("Accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

joblib.dump(model, BASE_DIR / "gender_model.pkl")

print("New model saved successfully!")
