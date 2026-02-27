from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from models.model import ModelBuilder
import os

app = Flask(__name__)
model = None
IMG_SIZE = 224

def load_model():
    global model
    checkpoint_path = 'checkpoints/best_model.h5'
    try:
        model = tf.keras.models.load_model(checkpoint_path)
    except:
        print("Loading model weights into architecture...")
        # Assuming EfficientNetB0 as default base if not specified
        builder = ModelBuilder(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=3, base_model_name='efficientnetb0')
        model = builder.build()
        model.load_weights(checkpoint_path)
    print("Model loaded.")

def preprocess_image(image, target_size):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = image_array / 255.0
    return image_array

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        image_data = Image.open(io.BytesIO(file.read()))
        processed_image = preprocess_image(image_data, target_size=(IMG_SIZE, IMG_SIZE))
        
        preds = model.predict(processed_image)
        # Assuming classes are sorted alphabetically: fire, normal, smoke
        # Check data/dataset.py logic or save class indices during training
        classes = ['fire', 'normal', 'smoke'] 
        class_idx = np.argmax(preds[0])
        confidence = float(preds[0][class_idx])
        label = classes[class_idx]

        return jsonify({"label": label, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    if not os.path.exists('checkpoints/best_model.h5'):
        print("Warning: Model checkpoint not found. Please train the model first.")
    else:
        load_model()
    
    app.run(host="0.0.0.0", port=5000)
