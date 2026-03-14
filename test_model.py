import os
import random
import warnings
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# ----------------------------------------------------
# ✅ TensorFlow setup (hide unnecessary logs)
# ----------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ----------------------------------------------------
# ✅ Paths
# ----------------------------------------------------
base_dir = r"C:\Users\udayg\Documents\CropDiseasePrediction\dataset\train"
model_path = r"C:\Users\udayg\Documents\CropDiseasePrediction\best_crop_model.h5"
class_json_path = r"C:\Users\udayg\Documents\CropDiseasePrediction\class_indices.json"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model file not found: {model_path}")
if not os.path.exists(class_json_path):
    raise FileNotFoundError(f"❌ Class label JSON not found: {class_json_path}")

# ----------------------------------------------------
# ✅ Load Model
# ----------------------------------------------------
print("🔄 Loading trained crop disease model...")
model = load_model(model_path)
print("✅ Model loaded successfully!\n")

# ----------------------------------------------------
# ✅ Load Class Labels (from JSON)
# ----------------------------------------------------
with open(class_json_path, "r") as f:
    class_indices = json.load(f)

# Reverse mapping index → label
class_labels = {int(v): k for k, v in class_indices.items()}

print("🧩 Loaded class label mapping successfully!")
print(f"🔢 Total classes: {len(class_labels)}\n")

# ----------------------------------------------------
# ✅ Confirm model output matches label count
# ----------------------------------------------------
output_classes = model.output_shape[-1]
if output_classes != len(class_labels):
    print(f"⚠️ WARNING: Model predicts {output_classes} classes but JSON has {len(class_labels)} labels.")
else:
    print("✅ Model and label count match perfectly!\n")

# ----------------------------------------------------
# ✅ Pick random test image from dataset/train
# ----------------------------------------------------
if not os.path.exists(base_dir):
    raise FileNotFoundError(f"❌ Dataset folder not found: {base_dir}")

# Choose a random class folder and image
class_folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
class_folder = random.choice(class_folders)
class_path = os.path.join(base_dir, class_folder)
valid_images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not valid_images:
    raise FileNotFoundError(f"❌ No images found in folder: {class_path}")

img_name = random.choice(valid_images)
img_path = os.path.join(class_path, img_name)

print(f"🖼️ Selected random test image:")
print(f"   📁 Class Folder : {class_folder}")
print(f"   🗂️ Image File   : {img_name}\n")

# ----------------------------------------------------
# ✅ Load and preprocess the image (match model input)
# ----------------------------------------------------
IMG_SIZE = (224, 224)  # Must match your MobileNetV2 model

img = image.load_img(img_path, target_size=IMG_SIZE)
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0  # normalize to [0,1]

# ----------------------------------------------------
# ✅ Make prediction
# ----------------------------------------------------
print("🤖 Running model prediction...\n")
preds = model.predict(x)
predicted_index = int(np.argmax(preds))
confidence = float(np.max(preds) * 100)

# Lookup label safely
result = class_labels.get(predicted_index, "Unknown")

# ----------------------------------------------------
# ✅ Show image with prediction
# ----------------------------------------------------
plt.imshow(image.load_img(img_path))
plt.axis("off")
plt.title(f"{result}\nConfidence: {confidence:.2f}%", fontsize=12, color='green')
plt.show()

# ----------------------------------------------------
# ✅ Print result in console
# ----------------------------------------------------
print("===========================================")
print(f"🌿 Predicted Disease : {result}")
print(f"💯 Confidence        : {confidence:.2f}%")
print("===========================================")

if "healthy" in result.lower():
    print("✅ The leaf appears healthy! 🌱")
else:
    print("⚠️ The leaf shows signs of disease. 🚜 Take preventive action.")
