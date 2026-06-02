
# PROJECT 2 data classification using Ai
# DecodeLabs Internship


# Importing libraries

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

#loadz dataset
iris = load_iris()

#input features
X = iris.data

#output labels
y = iris.target

#splitting dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

#creates model
model = DecisionTreeClassifier()

#train model
model.fit(X_train, y_train)

#predictions
predictions = model.predict(X_test)

#check accuracy
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)