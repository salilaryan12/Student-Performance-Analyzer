
import joblib
from pathlib import Path
import pandas as pd

# Locate the saved model
project_dir = Path(__file__).resolve().parents[1]

model_path = project_dir / "reports" / "best_student_model.pkl"

# Load the trained model
model = joblib.load(model_path)

print("MODEL LOADED SUCCESSFULLY")
print("==========================")


# Create sample student data
student = pd.DataFrame([{
    "school": "GP",
    "sex": "M",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 4,
    "Fedu": 3,
    "Mjob": "teacher",
    "Fjob": "services",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 3,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 2,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
    "absences": 2,
    "G1": 14,
    "G2": 15
}])

# Predict final grade
prediction = model.predict(student)

print("\nSTUDENT GRADE PREDICTION")
print("========================")
print("Predicted final grade:", round(prediction[0], 2))
