



import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import time

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix

tf.keras.utils.set_random_seed(42)

print("TensorFlow Version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))


# 2. LOAD CIFAR-10 DATASET

(x_train_raw, y_train), (x_test_raw, y_test) = cifar10.load_data()

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

x_train_raw = x_train_raw[:10000]
y_train = y_train[:10000].ravel()

x_test_raw = x_test_raw[:2000]
y_test = y_test[:2000].ravel()

x_train = x_train_raw.astype("float32") / 255.0
x_test = x_test_raw.astype("float32") / 255.0

NUM_CLASSES = 10
BATCH_SIZE = 64

print("Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)


# 3. DISPLAY SAMPLE IMAGES

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train_raw[i])
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.tight_layout()
plt.show()


# 4. DATA AUGMENTATION

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08)
])

def make_dataset(images, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))

    if training:
        ds = ds.shuffle(5000, seed=42)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds

train_ds = make_dataset(x_train, y_train, True)
test_ds = make_dataset(x_test, y_test)


# 5. BUILD PLAIN CNN

def build_plain_cnn():

    inputs = layers.Input(shape=(32, 32, 3))

    x = data_augmentation(inputs)

    x = layers.Conv2D(32, 3, padding="same", use_bias=False,
                      name="plain_conv1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False,
                      name="plain_conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False,
                      name="plain_conv3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return models.Model(inputs, outputs, name="Plain_CNN")


plain_model = build_plain_cnn()

plain_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

plain_model.summary()


# 6. BUILD RESIDUAL CNN

def residual_block(x, filters, stride=1, name="res"):

    shortcut = x

    x = layers.Conv2D(
        filters, 3, strides=stride,
        padding="same", use_bias=False,
        name=f"{name}_conv1"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, 3, padding="same",
        use_bias=False, name=f"{name}_conv2"
    )(x)

    x = layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:

        shortcut = layers.Conv2D(
            filters, 1, strides=stride,
            padding="same", use_bias=False
        )(shortcut)

        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)

    return x


def build_residual_cnn():

    inputs = layers.Input(shape=(32, 32, 3))

    x = data_augmentation(inputs)

    x = layers.Conv2D(
        32, 3, padding="same", use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = residual_block(x, 32, name="res_block1")
    x = residual_block(x, 64, stride=2, name="res_block2")
    x = residual_block(x, 128, stride=2, name="res_block3")

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return models.Model(inputs, outputs, name="Residual_CNN")


residual_model = build_residual_cnn()

residual_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

residual_model.summary()


# 7. TRAIN PLAIN CNN

start = time.time()

plain_history = plain_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=5
)

plain_time = time.time() - start

plain_loss, plain_acc = plain_model.evaluate(test_ds, verbose=0)


# 8. TRAIN RESIDUAL CNN

start = time.time()

residual_history = residual_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=5
)

residual_time = time.time() - start

residual_loss, residual_acc = residual_model.evaluate(
    test_ds, verbose=0
)


# 9. COMPARE PLAIN AND RESIDUAL CNN

cnn_results = pd.DataFrame({
    "Model": ["Plain CNN", "Residual CNN"],
    "Accuracy": [plain_acc, residual_acc],
    "Loss": [plain_loss, residual_loss],
    "Training Time": [plain_time, residual_time]
})

print(cnn_results)


# 10. ACCURACY AND LOSS GRAPHS

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)

plt.plot(plain_history.history["accuracy"], label="Plain CNN")
plt.plot(residual_history.history["accuracy"], label="Residual CNN")

plt.title("Training Accuracy Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(plain_history.history["loss"], label="Plain CNN")
plt.plot(residual_history.history["loss"], label="Residual CNN")

plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


# 11. PREPARE DATA FOR MOBILENETV2

MOBILE_SIZE = 96

def prepare_for_mobilenet(images):

    resized = tf.image.resize(
        images, (MOBILE_SIZE, MOBILE_SIZE)
    )

    return preprocess_input(resized * 255.0)


x_train_mobile = prepare_for_mobilenet(x_train)
x_test_mobile = prepare_for_mobilenet(x_test)

mobile_train_ds = make_dataset(
    x_train_mobile, y_train, True
)

mobile_test_ds = make_dataset(
    x_test_mobile, y_test
)


# 12. LOAD PRETRAINED MOBILENETV2

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(MOBILE_SIZE, MOBILE_SIZE, 3)
)

base_model.trainable = False

inputs = layers.Input(shape=(MOBILE_SIZE, MOBILE_SIZE, 3))

x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)

outputs = layers.Dense(
    NUM_CLASSES, activation="softmax"
)(x)

frozen_model = models.Model(inputs, outputs)

frozen_model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

frozen_model.summary()


# 13. FROZEN FEATURE EXTRACTION

frozen_history = frozen_model.fit(
    mobile_train_ds,
    validation_data=mobile_test_ds,
    epochs=4
)

frozen_loss, frozen_acc = frozen_model.evaluate(
    mobile_test_ds, verbose=0
)

print("Frozen Feature Extraction Accuracy:", frozen_acc)


# 14. PARTIAL FINE-TUNING

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

frozen_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# 15. TRAIN FINE-TUNED MODEL

finetune_history = frozen_model.fit(
    mobile_train_ds,
    validation_data=mobile_test_ds,
    epochs=3
)

finetune_loss, finetune_acc = frozen_model.evaluate(
    mobile_test_ds, verbose=0
)

print("Partial Fine-Tuning Accuracy:", finetune_acc)


# 16. COMPARE ALL MODELS

results = pd.DataFrame({
    "Model": [
        "Plain CNN",
        "Residual CNN",
        "MobileNetV2 Frozen",
        "MobileNetV2 Fine-Tuned"
    ],

    "Accuracy": [
        plain_acc,
        residual_acc,
        frozen_acc,
        finetune_acc
    ],

    "Loss": [
        plain_loss,
        residual_loss,
        frozen_loss,
        finetune_loss
    ]
})

print(results)

plt.figure(figsize=(10, 5))

plt.bar(results["Model"], results["Accuracy"])

plt.title("Comparison of All Models")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# 17. FEATURE MAP VISUALIZATION

feature_model = models.Model(
    inputs=plain_model.input,
    outputs=plain_model.get_layer("plain_conv1").output
)

sample_image = x_test[0:1]

feature_maps = feature_model.predict(
    sample_image, verbose=0
)

plt.figure(figsize=(12, 8))

for i in range(min(16, feature_maps.shape[-1])):

    plt.subplot(4, 4, i + 1)

    plt.imshow(
        feature_maps[0, :, :, i],
        cmap="viridis"
    )

    plt.title(f"Feature Map {i+1}")
    plt.axis("off")

plt.suptitle("CNN Feature Maps")
plt.tight_layout()
plt.show()


# 18. GRAD-CAM IMPLEMENTATION

grad_model = tf.keras.Model(
    inputs=frozen_model.inputs,
    outputs=[
        base_model.get_layer("out_relu").output,
        frozen_model.output
    ]
)


def make_gradcam_heatmap(image_batch, model):

    with tf.GradientTape() as tape:

        conv_outputs, predictions = model(
            image_batch, training=False
        )

        predicted_class = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_class]

    grads = tape.gradient(class_score, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return (
        heatmap.numpy(),
        int(predicted_class.numpy()),
        predictions.numpy()[0]
    )


# 19. DISPLAY GRAD-CAM

image_index = 0

grad_input = x_test_mobile[
    image_index:image_index + 1
]

heatmap, predicted_class, probabilities = make_gradcam_heatmap(
    grad_input, grad_model
)

heatmap_resized = tf.image.resize(
    heatmap[..., np.newaxis],
    (32, 32)
).numpy().squeeze()

original_image = x_test_raw[image_index]

print("Actual Class:", class_names[y_test[image_index]])
print("Predicted Class:", class_names[predicted_class])
print("Confidence:", probabilities[predicted_class])


plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap_resized, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(original_image)
plt.imshow(heatmap_resized, cmap="jet", alpha=0.4)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()


# 20. CLASSIFICATION REPORT

test_probabilities = frozen_model.predict(
    mobile_test_ds
)

test_predictions = np.argmax(
    test_probabilities, axis=1
)

print(classification_report(
    y_test,
    test_predictions,
    target_names=class_names,
    zero_division=0
))


# 21. CONFUSION MATRIX

cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.show()


# 22. FINAL RESULTS

print("\n========== FINAL RESULTS ==========")

print("Plain CNN Accuracy:", plain_acc)
print("Residual CNN Accuracy:", residual_acc)

print("Frozen MobileNetV2 Accuracy:", frozen_acc)
print("Fine-Tuned MobileNetV2 Accuracy:", finetune_acc)

print("\nBest Model:",
      results.loc[results["Accuracy"].idxmax(), "Model"])

print("\nExperiment Completed Successfully!")
