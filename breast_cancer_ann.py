# Breast Cancer Classification using ANN
# Install: pip install tensorflow numpy pandas matplotlib scikit-learn

import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# Makes results repeatable
tf.keras.utils.set_random_seed(42)

# 1. Load dataset
data = load_breast_cancer()
X = data.data
y = data.target          # 0 = Malignant, 1 = Benign

# 2. Explore data
df = pd.DataFrame(X, columns=data.feature_names)
df["target"] = y
print("First five records:\n", df.head())
print("\nRows and columns:", df.shape)
print("\nFeature names:\n", list(data.feature_names))
print("\nTarget classes (0, 1):", list(data.target_names))
print("\nClass counts:\n", df["target"].value_counts())

# 3. Split 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale features (fit only on training data)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Build ANN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.summary()

# 6. Compile and train
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=30, batch_size=16,
                    validation_split=0.2)

# 7. Evaluate
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTraining Accuracy: {train_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

y_prob = model.predict(X_test)
y_pred = (y_prob > 0.5).astype(int).ravel()

# 8. Performance analysis
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=data.target_names))

# 9. Plot accuracy
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("accuracy_graph.png")
plt.show()
