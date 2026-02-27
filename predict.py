import argparse
import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from models.model import ModelBuilder

def predict_image(model, img_path, img_size=224):
    img = image.load_img(img_path, target_size=(img_size, img_size))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0

    preds = model.predict(x)
    class_idx = np.argmax(preds[0])
    confidence = preds[0][class_idx]
    
    classes = ['fire', 'normal', 'smoke'] # Note: Verify class order from training!
    # Ideally, load class indices from a saved file (e.g., json) during training.
    # For now, assuming alphabetical order which flow_from_directory/dataframe uses by default.
    # fire, normal, smoke -> f, n, s. Alphabetical: fire, normal, smoke.
    # Wait: f, n, s.
    # fire: f
    # normal: n
    # smoke: s
    # Alphabetical: fire, normal, smoke.
    
    predicted_class = classes[class_idx]
    return predicted_class, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Fire/Smoke from Image")
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.h5', help='Path to model file')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Model not found at {args.model_path}")
        exit(1)

    try:
        model = tf.keras.models.load_model(args.model_path)
    except:
        # Fallback if custom objects or architecture definition needed
        print("Loading model weights into architecture...")
        # Assuming EfficientNetB0 as default base if not specified in args (but args doesn't have base_model here)
        # We should probably save architecture config or just try one.
        # For simplicity, let's assume EfficientNetB0 as per default in train.py
        builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name='efficientnetb0') 
        model = builder.build()
        model.load_weights(args.model_path)

    label, conf = predict_image(model, args.image_path, args.img_size)
    print(f"Prediction: {label} ({conf:.2f})")
