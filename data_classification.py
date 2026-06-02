# =========================================
# PROJECT 2 - DATA CLASSIFICATION USING AI
# DecodeLabs Internship
# =========================================

# Importing libraries

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Loading dataset

iris = load_iris()

# Input features

X = iris.data

# Output labels

y = iris.target

# Splitting dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Creating model

model = DecisionTreeClassifier()

# Training model

model.fit(X_train, y_train)

# Making predictions

predictions = model.predict(X_test)

# Checking accuracy

accuracy = accuracy_score(y_test, predictions)

# Printing result

print("Model Accuracy:", accuracy)