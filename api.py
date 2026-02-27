from flask import Flask, request, jsonify
import torch
from torchvision import transforms
from PIL import Image
import io
import os
import numpy as np
from models.model import FireSmokeModel

app = Flask(__name__)
model = None
device = None
IMG_SIZE = 224

def load_model():
    """
    Load the trained model. Called on application startup.
    """
    global model, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checkpoint_path = 'checkpoints/best_model.pth'
    
    # Check if model exists
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Model checkpoint not found at {checkpoint_path}. Please train the model first.")
        return

    try:
        # Initialize model architecture
        # Defaulting to efficientnetb0 as in original code logic, or we could load config
        model = FireSmokeModel(num_classes=3, base_model_name='efficientnetb0', pretrained=False)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model = model.to(device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

def get_image_tiles(img, tile_grid=(2, 2)):
    """
    Split image into tiles.
    Args:
        img: PIL Image
        tile_grid: (rows, cols)
    Returns:
        List of PIL Images (tiles) + the original image resized
    """
    tiles = []
    w, h = img.size
    rows, cols = tile_grid
    
    tile_w = w // cols
    tile_h = h // rows
    
    # Add tiles
    for i in range(rows):
        for j in range(cols):
            left = j * tile_w
            upper = i * tile_h
            right = left + tile_w
            lower = upper + tile_h
            tile = img.crop((left, upper, right, lower))
            tiles.append(tile)
            
    # Also add the center crop (to catch objects in the middle of grid lines)
    center_w = w // 2
    center_h = h // 2
    half_tile_w = tile_w // 2
    half_tile_h = tile_h // 2
    
    # 5th tile: Center
    if rows > 1 and cols > 1:
        left = center_w - half_tile_w
        upper = center_h - half_tile_h
        right = center_w + half_tile_w
        lower = center_h + half_tile_h
        center_tile = img.crop((left, upper, right, lower))
        tiles.append(center_tile)
        
    return tiles

def preprocess_images_tiled(image_bytes):
    """
    Preprocess image bytes for model input using tiling strategy.
    Returns batch of tensors.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Always include full image
        images_to_process = [image]
        
        # Add tiles
        tiles = get_image_tiles(image, tile_grid=(2, 2))
        images_to_process.extend(tiles)
        
        tensors = []
        for img in images_to_process:
            tensors.append(transform(img))
            
        return torch.stack(tensors)
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.
    
    Method: POST
    Form-Data: file=<image_file>
    
    Returns:
        JSON: {"label": "fire", "confidence": 0.98}
    """
    global model, device
    
    if model is None:
        # Try loading again if not loaded
        load_model()
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        # Read image file
        image_bytes = file.read()
        
        # Preprocess with tiling
        input_tensor = preprocess_images_tiled(image_bytes)
        if input_tensor is None:
            return jsonify({"error": "Invalid image file"}), 400
            
        input_tensor = input_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        # Aggregate Results
        classes = sorted(['fire', 'smoke', 'normal'])
        fire_idx = classes.index('fire')
        smoke_idx = classes.index('smoke')
        
        probs_np = probs.cpu().numpy() # Shape: (N_tiles, 3)
        
        # Strategy: Max confidence trigger
        best_fire_prob = probs_np[:, fire_idx].max()
        best_smoke_prob = probs_np[:, smoke_idx].max()
        
        final_probs = probs_np[0] # Default to full image
        
        # Heuristic thresholding
        if best_fire_prob > 0.5:
            tile_idx = probs_np[:, fire_idx].argmax()
            final_probs = probs_np[tile_idx]
            print(f"DEBUG: Fire detected in tile {tile_idx} with prob {best_fire_prob:.4f}")
        elif best_smoke_prob > 0.5:
            tile_idx = probs_np[:, smoke_idx].argmax()
            final_probs = probs_np[tile_idx]
            print(f"DEBUG: Smoke detected in tile {tile_idx} with prob {best_smoke_prob:.4f}")
        
        class_idx = final_probs.argmax()
        confidence = float(final_probs[class_idx])
        label = classes[class_idx]

        return jsonify({"label": label, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    # host="0.0.0.0" allows external access
    app.run(host="0.0.0.0", port=5000)
