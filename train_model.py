import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

df = pd.read_csv("dataset/advertising.csv")

print(df.head())

print(df.info())

print(df.describe())

print(df.shape)
print(df.isnull().sum())

df = df.drop(columns=[
    'Ad Topic Line',
    'City',
    'Country',
    'Timestamp'
])


X = df.drop("Clicked on Ad", axis=1)

y = df["Clicked on Ad"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Accuracy")
cm = confusion_matrix(y_test, prediction)

print(cm)

print(accuracy_score(y_test, prediction))

print(confusion_matrix(y_test, prediction))

print(classification_report(y_test, prediction))

joblib.dump(model, "model/logistic_model.pkl")

print("Model Saved Successfully")