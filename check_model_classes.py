from tensorflow.keras.models import load_model

model = load_model("best_crop_model.h5")
print("\n🔍 Model Output Shape:", model.output_shape)
print("🔢 Number of output classes:", model.output_shape[-1])
