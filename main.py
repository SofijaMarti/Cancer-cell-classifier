
import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from tensorflow.keras import Sequential, layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =====================================================
# 1. CONFIGURATION
# =====================================================
tf.get_logger().setLevel(logging.ERROR)
SEED = 123
np.random.seed(SEED)
tf.random.set_seed(SEED)
DATASET_PATH = "./C-NMC_Leukemia/training_data"
IMG_SIZE = (64, 64)
BATCH_SIZE = 64
EPOCHS = 20
CLASS_NAMES = ["Healthy", "Leukemia"]

# =====================================================
# 2. IMAGE DATASET COLLECTION
# =====================================================
image_paths = []
image_labels = []
for fold in ["fold_0", "fold_1", "fold_2"]:
    for class_name, label in [("hem", 0), ("all", 1)]:
        folder = os.path.join(DATASET_PATH, fold, class_name)
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Directory does not exist: {folder}"
            )
        for filename in os.listdir(folder):
            if filename.lower().endswith((".bmp", ".png", ".jpg", ".jpeg")):
                image_path = os.path.join(folder, filename)
                image_paths.append(image_path)
                image_labels.append(label)

df = pd.DataFrame({
    "image_paths": image_paths,
    "image_labels": image_labels
})

df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
print("\nTotal number of images:", len(df))
print("\nNumber of images per class:")
print(df["image_labels"].value_counts().rename({
    0: "Healthy",
    1: "Leukemia"
}))

# =====================================================
# 3. VISUALIZATION OF CLASS DISTRIBUTION
# =====================================================
class_counts = df["image_labels"].value_counts().sort_index()
plt.figure(figsize=(7, 5))
plt.bar(
    CLASS_NAMES,
    [class_counts.get(0, 0), class_counts.get(1, 0)],
    color=["palegreen", "tomato"]
)
plt.title("Distribution of Images by Class")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.show()

# =====================================================
# 4. SPLITTING DATA INTO TRAINING, VALIDATION AND TEST SETS
# =====================================================
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["image_labels"]
)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.20,
    random_state=SEED,
    stratify=train_df["image_labels"]
)

print("\nDataset distribution:")
print("Training set:", len(train_df), "images")
print("Validation set:", len(val_df), "images")
print("Test set:", len(test_df), "images")

# =====================================================
# 5. IMAGE LOADING AND PREPROCESSING
# =====================================================
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_bmp(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)
    label = tf.cast(label, tf.int32)
    return image, label

def create_dataset(dataframe, training=False):
    paths = dataframe["image_paths"].values
    labels = dataframe["image_labels"].values
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )
    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED
        )
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

Xtrain = create_dataset(train_df, training=True)
Xval = create_dataset(val_df)
Xtest = create_dataset(test_df)

# =====================================================
# 6. VISUALIZATION OF SAMPLE IMAGES
# =====================================================
plt.figure(figsize=(12, 7))
for images, labels in Xtrain.take(1):
    for i in range(min(6, len(images))):
        plt.subplot(2, 3, i + 1)
        plt.imshow(
            images[i].numpy().astype("uint8")
        )
        plt.title(CLASS_NAMES[int(labels[i])])
        plt.axis("off")
plt.suptitle("Sample Images from the Training Set")
plt.tight_layout()
plt.show()

# =====================================================
# 7. CNN MODEL ARCHITECTURE
# =====================================================
model = Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Rescaling(1.0 / 255),
    layers.Conv2D(
        16,
        3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    layers.MaxPooling2D(),
    layers.Conv2D(
        32,
        3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    layers.MaxPooling2D(),
    layers.Conv2D(
        64,
        3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),
    layers.Dense(
        2,
        activation="softmax"
    )
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# =====================================================
# 8. TRAINING CALLBACKS
# =====================================================
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

# =====================================================
# 9. MODEL TRAINING
# =====================================================
history = model.fit(
    Xtrain,
    epochs=EPOCHS,
    validation_data=Xval,
    callbacks=[
        early_stopping,
        reduce_lr
    ],
    verbose=1
)

# =====================================================
# 10. VISUALIZATION OF ACCURACY AND LOSS
# =====================================================
accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(accuracy, label="Training Accuracy")
plt.plot(val_accuracy, label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()

# =====================================================
# 11. MODEL EVALUATION
# =====================================================
test_loss, test_accuracy = model.evaluate(
    Xtest,
    verbose=1
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# =====================================================
# 12. PREDICTIONS ON THE TEST SET
# =====================================================
true_labels = []
predicted_labels = []
all_test_images = []
for images, labels in Xtest:
    predictions = model.predict(
        images,
        verbose=0
    )
    predicted = np.argmax(
        predictions,
        axis=1
    )
    true_labels.extend(labels.numpy())
    predicted_labels.extend(predicted)
    all_test_images.extend(images.numpy())

true_labels = np.array(true_labels)
predicted_labels = np.array(predicted_labels)
all_test_images = np.array(all_test_images)

print("\nOverall Test Accuracy:", accuracy_score(
    true_labels,
    predicted_labels) * 100, "%")
print("\nClassification Report:\n")
print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

# =====================================================
# 13. CONFUSION MATRIX
# =====================================================
cm = confusion_matrix(
    true_labels,
    predicted_labels,
    normalize="true"
)
cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)
cm_display.plot(
    cmap="Blues",
    values_format=".2f"
)
plt.title("Confusion Matrix - Test Set")
plt.show()

# =====================================================
# 14. CORRECTLY CLASSIFIED IMAGES
# =====================================================
correct_indices = np.where(
    true_labels == predicted_labels
)[0]

plt.figure(figsize=(14, 8))

plt.suptitle(
    "Correctly Classified Images",
    fontsize=16
)

for i, index in enumerate(correct_indices[:6]):
    plt.subplot(2, 3, i + 1)
    plt.imshow(
        all_test_images[index].astype("uint8")
    )
    plt.title(
        f"Predicted: {CLASS_NAMES[predicted_labels[index]]}\n"
        f"Actual: {CLASS_NAMES[true_labels[index]]}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# =====================================================
# 15. INCORRECTLY CLASSIFIED IMAGES
# =====================================================
incorrect_indices = np.where(
    true_labels != predicted_labels
)[0]

plt.figure(figsize=(14, 8))

plt.suptitle(
    "Incorrectly Classified Images",
    fontsize=16
)

for i, index in enumerate(incorrect_indices[:6]):
    plt.subplot(2, 3, i + 1)
    plt.imshow(
        all_test_images[index].astype("uint8")
    )
    plt.title(
        f"Predicted: {CLASS_NAMES[predicted_labels[index]]}\n"
        f"Actual: {CLASS_NAMES[true_labels[index]]}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# =====================================================
# 16. SAVING THE TRAINED MODEL
# =====================================================
model.save("leukemia_cnn_model.keras")
print("\nThe model has been successfully saved!")
