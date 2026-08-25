import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
import matplotlib.pyplot as plt
import time

NUM_EPOCHS = 100
# -----------------------------
# Load data
# -----------------------------
X = np.loadtxt("training_inputs.csv", delimiter=",")
Y = np.loadtxt("training_outputs.csv", delimiter=",")

# Validate shapes
assert X.shape[1] == 40, f"Expected 40 input features, got {X.shape[1]}"
assert Y.shape[1] == 78, f"Expected 78 output features, got {Y.shape[1]}"

print(X.shape)
print(Y.shape)

# Split outputs into 6 groups of 13
Y_split = np.split(Y, 6, axis=1)  # list of 6 arrays, each (N, 13)

# -----------------------------
# Build model
# -----------------------------
inputs = keras.Input(shape=(40,))

x = layers.Dense(128, activation="relu")(inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dense(96, activation="relu")(x)

# 6 softmax heads (each 13 classes)
outputs = [layers.Dense(13, activation="softmax", name=f"out_{i}")(x) for i in range(6)]

model = keras.Model(inputs=inputs, outputs=outputs)

# load prexisting model to continue training
# model = keras.models.load_model("model_test2.h5")

# -----------------------------
# Compile model
# -----------------------------


model.compile(
    optimizer="adam",
    loss=["categorical_crossentropy"] * 6,
    #metrics=["accuracy"] * 6
)



# -----------------------------
# Train
# -----------------------------
start = time.perf_counter()
history = model.fit(
    X,
    Y_split,
    epochs=NUM_EPOCHS,
    batch_size=16384,
    validation_split=0.1,
    shuffle=True,
    validation_freq=5,

    verbose=2
)
end = time.perf_counter()
total_time = end - start
time_per_epoch = total_time / NUM_EPOCHS
print(f"Training complete in {total_time:.2f}s at {time_per_epoch:.4f}s/epoch")

# -----------------------------
# Plot loss
# -----------------------------
val_loss = [([i] * 10) for i in history.history['val_loss']]
val_loss_history = []


for i in val_loss:
    val_loss_history += i
    
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(val_loss_history, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Model Loss During Training')
plt.show()

# Optional: plot per-output losses
plt.figure()
for i in range(6):
    plt.plot(history.history[f'out_{i}_loss'], label=f'out_{i}_loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Per-Output Training Loss')
plt.show()

# -----------------------------
# Save model
# -----------------------------
model.save("model_test2.h5")

print("Model saved to model_test2.h5")