import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("cleaned_player_performance.csv")

# Create target
df['potential_score'] = (
    df['offensive_contribution'] +
    df['creativity_score'] +
    df['defensive_contribution'] +
    df['stamina_score']
) / 4

df['player_tier'] = pd.cut(
    df['potential_score'],
    bins=[0,40,70,100],
    labels=['Average','Good','Elite']
)

# Features
X = df[
    [
        'offensive_contribution',
        'creativity_score',
        'defensive_contribution',
        'stamina_score'
    ]
]

# Target
y = df['player_tier']

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Train / Validation / Test
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Validation accuracy
val_pred = model.predict(X_val)
val_accuracy = accuracy_score(y_val, val_pred)

# Test accuracy
test_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_pred)

print("Validation Accuracy:", val_accuracy)
print("Test Accuracy:", test_accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, test_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, test_pred))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
).plot()




import joblib

joblib.dump(model, "models/random_forest.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")