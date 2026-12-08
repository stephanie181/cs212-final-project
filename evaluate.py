"""
    Stephanie Rodriguez
    12/07/2026
    Used Claude.ai for debugging and tutoring
    tests the model on the validation photos and prints a
    classification report and confusion matrix.
"""

import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

model = tf.keras.models.load_model("recycle_model_v5.keras")

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset-six",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(180, 180),
    batch_size=32
)
class_names = val_ds.class_names

y_true = []
y_pred = []
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print(classification_report(y_true, y_pred, target_names=class_names))
print(confusion_matrix(y_true, y_pred))
