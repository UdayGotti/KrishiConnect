# =====================================================
# 🌾 Crop Disease Detection - Transfer Learning (Fast + Accurate)
# =====================================================

import os
import json
import warnings
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# -----------------------------------------------------
# 🧹 Step 1: Environment Setup & Dataset Cleaning
# -----------------------------------------------------
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.get_logger().setLevel('ERROR')

base_dir = r"C:\Users\udayg\Documents\CropDiseasePrediction\dataset"
train_dir = os.path.join(base_dir, "train")

if not os.path.exists(train_dir):
    raise FileNotFoundError(f"❌ Training dataset not found: {train_dir}")

print("🧹 Checking and cleaning dataset for corrupted images...")
for split in ['train']:
    split_dir = os.path.join(base_dir, split)
    for class_folder in os.listdir(split_dir):
        class_dir = os.path.join(split_dir, class_folder)
        if not os.path.isdir(class_dir):
            continue
        for filename in os.listdir(class_dir):
            file_path = os.path.join(class_dir, filename)
            try:
                with Image.open(file_path) as img:
                    img.verify()
            except Exception:
                print(f"🗑️ Removing corrupt image: {file_path}")
                os.remove(file_path)
print("✅ Dataset verified and cleaned.\n")

# -----------------------------------------------------
# ⚙️ Step 2: Data Preprocessing & Augmentation
# -----------------------------------------------------
print("⚙️ Preparing data generators...")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# ✅ Save class indices mapping
with open("class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)

print("\n🧩 Class labels detected:")
for label, idx in sorted(train_data.class_indices.items(), key=lambda x: x[1]):
    print(f"{idx}: {label}")
print(f"\n✅ Saved class label mapping to 'class_indices.json'")
print(f"🧾 Total Classes: {train_data.num_classes}\n")

# -----------------------------------------------------
# 🧠 Step 3: Build Model using Transfer Learning
# -----------------------------------------------------
print("🧠 Building Transfer Learning model (MobileNetV2)...")

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze most layers, unfreeze last 20 for fine-tuning
for layer in base_model.layers[:-20]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------------------------------
# 🚀 Step 4: Train Model (Efficient & Accurate)
# -----------------------------------------------------
checkpoint = ModelCheckpoint(
    'best_crop_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

print("\n🚀 Starting training with MobileNetV2...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

print("\n✅ Training complete! Best model saved as 'best_crop_model.h5'.\n")

# -----------------------------------------------------
# 📊 Step 5: Plot Accuracy & Loss
# -----------------------------------------------------
print("📊 Plotting training performance...")

plt.figure(figsize=(10, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_results.png")
plt.close()

print("📈 Training results saved as 'training_results.png'")
print(f"🔢 Model output layer: {model.output_shape[-1]} classes")
print("\n🎉 Model training completed successfully. It’s faster, more accurate, and ready for Flask deployment.")
