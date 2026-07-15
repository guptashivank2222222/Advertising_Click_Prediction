import joblib
import pandas as pd

model = joblib.load("model/logistic_model.pkl")

new_data = pd.DataFrame({
    "Daily Time Spent on Site":[65],
    "Age":[30],
    "Area Income":[60000],
    "Daily Internet Usage":[180],
    "Male":[1]
})

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("Customer Will  Click Ad")
else:
    print("Customer Will not  Click Ad")