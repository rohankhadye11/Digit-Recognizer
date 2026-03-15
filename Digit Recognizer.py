# Digit Recognizer – Kaggle Competition

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

## Installing and Importing Required Libraries

# Upload kaggle.json
from google.colab import files
files.upload()

## Loading the Dataset

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print(train.shape)
print(test.shape)

train.head()

## Visualizing Sample Digits

plt.figure(figsize=(8,8))

for i in range(9):
    plt.subplot(3,3,i+1)
    img = train.iloc[i,1:].values.reshape(28,28)
    plt.imshow(img, cmap='gray')
    plt.title("Label: " + str(train.iloc[i,0]))
    plt.axis("off")

plt.show()

## Preparing the Data

X = train.drop("label", axis=1)
y = train["label"]

# Normalize pixel values
X = X / 255.0
test = test / 255.0

# Train validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)

## Model 1 – Support Vector Machine (SVM)

svm_model = SVC(kernel='rbf')

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_val)

svm_acc = accuracy_score(y_val, svm_pred)

print("SVM Accuracy:", svm_acc)

## Model 2 – K-Nearest Neighbors (KNN)

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_val)

knn_acc = accuracy_score(y_val, knn_pred)

print("KNN Accuracy:", knn_acc)

## Model 3 – Neural Network

model = Sequential([
    Dense(256, activation='relu', input_shape=(784,)),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64
)

## Evaluating the Neural Network

val_loss, val_acc = model.evaluate(X_val, y_val)

print("Neural Network Accuracy:", val_acc)

## Predicting Labels for the Test Dataset

predictions = model.predict(test)

pred_labels = np.argmax(predictions, axis=1)

pred_labels[:10]

## Creating the Kaggle Submission File

from google.colab import files

submission = pd.DataFrame({
    "ImageId": np.arange(1, len(pred_labels)+1),
    "Label": pred_labels
})

submission.to_csv("submission.csv", index=False)

# Download the file to your computer
files.download("submission.csv")

submission.head()