from flask import Flask, request, jsonify, send_from_directory, url_for
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
import io
import os
import numpy as np
import uuid
from models.model import FireSmokeModel

app = Flask(__name__)
model = None
device = None
IMG_SIZE = 224

# Configuration for static files
RESULT_FOLDER = os.path.join('static', 'results')
if not os.path.exists(RESULT_FOLDER):
    os.makedirs(RESULT_FOLDER)

app.config['RESULT_FOLDER'] = RESULT_FOLDER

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
    Split image into tiles and return tiles along with their coordinates.
    Args:
        img: PIL Image
        tile_grid: (rows, cols)
    Returns:
        List of tuples: (tile_image, (left, upper, right, lower))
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
            tiles.append((tile, (left, upper, right, lower)))
            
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
        tiles.append((center_tile, (left, upper, right, lower)))
        
    return tiles

def preprocess_images_tiled(image_bytes):
    """
    Preprocess image bytes for model input using tiling strategy.
    Returns:
        batch_tensor: Torch tensor of stacked images
        original_image: PIL Image
        coords: List of coordinates corresponding to each tile (None for full image)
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
        coords_list = [None] # Full image has no specific crop coords relative to itself
        
        # Add tiles
        tiles_with_coords = get_image_tiles(image, tile_grid=(2, 2))
        for tile, coord in tiles_with_coords:
            images_to_process.append(tile)
            coords_list.append(coord)
        
        tensors = []
        for img in images_to_process:
            tensors.append(transform(img))
            
        return torch.stack(tensors), image, coords_list
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None, None

@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.
    
    Method: POST
    Form-Data: file=<image_file>
    
    Returns:
        JSON: {
            "label": "fire", 
            "confidence": 0.98,
            "image_url": "http://.../static/results/..."
        }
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
        input_tensor, original_image, coords_list = preprocess_images_tiled(image_bytes)
        if input_tensor is None:
            return jsonify({"error": "Invalid image file"}), 400
            
        input_tensor = input_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        # Aggregate Results and Draw Boxes
        classes = sorted(['fire', 'smoke', 'normal'])
        fire_idx = classes.index('fire')
        smoke_idx = classes.index('smoke')
        
        probs_np = probs.cpu().numpy() # Shape: (N_tiles, 3)
        
        draw = ImageDraw.Draw(original_image)
        
        # Strategy: Find single best bounding box
        
        best_fire_conf = 0.0
        best_fire_box = None
        
        best_smoke_conf = 0.0
        best_smoke_box = None
        
        # Check tiles (start from index 1)
        for i in range(1, len(probs_np)):
            prob_fire = probs_np[i][fire_idx]
            prob_smoke = probs_np[i][smoke_idx]
            coord = coords_list[i]
            
            if prob_fire > best_fire_conf:
                best_fire_conf = prob_fire
                best_fire_box = coord
            
            if prob_smoke > best_smoke_conf:
                best_smoke_conf = prob_smoke
                best_smoke_box = coord
                
        # Also check full image (index 0)
        full_fire_conf = probs_np[0][fire_idx]
        full_smoke_conf = probs_np[0][smoke_idx]
        
        # Decide what to draw
        # Priority: Fire > Smoke
        
        detected_box = None
        box_color = None
        
        final_probs = probs_np[0] # Default to full image if nothing significant detected
        
        if best_fire_conf > 0.5:
            # If tile confidence is good, use tile box
            detected_box = best_fire_box
            box_color = "red"
            tile_idx = probs_np[:, fire_idx].argmax()
            final_probs = probs_np[tile_idx]
        elif full_fire_conf > 0.5:
            # If no good tile but full image says fire, use full box
            detected_box = (0, 0, original_image.width, original_image.height)
            box_color = "red"
            final_probs = probs_np[0]
        elif best_smoke_conf > 0.5:
            detected_box = best_smoke_box
            box_color = "orange"
            tile_idx = probs_np[:, smoke_idx].argmax()
            final_probs = probs_np[tile_idx]
        elif full_smoke_conf > 0.5:
            detected_box = (0, 0, original_image.width, original_image.height)
            box_color = "orange"
            final_probs = probs_np[0]
            
        if detected_box and box_color:
            draw.rectangle(detected_box, outline=box_color, width=5)

        # Save image to static folder
        filename = f"{uuid.uuid4()}.jpg"
        filepath = os.path.join(app.config['RESULT_FOLDER'], filename)
        original_image.save(filepath, 'JPEG')
        
        # Generate URL
        image_url = url_for('static', filename=f'results/{filename}', _external=True)
        
        class_idx = final_probs.argmax()
        confidence = float(final_probs[class_idx])
        label = classes[class_idx]
        
        return jsonify({
            "label": label,
            "confidence": confidence,
            "image_url": image_url
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    # host="0.0.0.0" allows external access
    app.run(host="0.0.0.0", port=5000)
