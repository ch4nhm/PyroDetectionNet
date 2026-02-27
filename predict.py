import argparse
import os
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
from models.model import FireSmokeModel
import numpy as np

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

def predict_image(model, img_path, img_size=224, device='cpu', use_tiling=True):
    """
    Predict class for a single image with optional tiling for small object detection.
    
    Args:
        model: Loaded PyTorch model.
        img_path (str): Path to image.
        img_size (int): Image size.
        device (str): 'cpu' or 'cuda'.
        use_tiling (bool): Whether to use tiling strategy.
        
    Returns:
        tuple: (Predicted Class, Confidence, Probability Dict, Processed Image with Boxes)
    """
    # 1. Load Image
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, 0.0, {}, None

    # Define transform
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Prepare batch of images
    images_to_process = [img] # Always include full image
    coords_list = [None]
    
    if use_tiling:
        # Add 2x2 grid tiles + center crop
        tiles_with_coords = get_image_tiles(img, tile_grid=(2, 2))
        for tile, coord in tiles_with_coords:
            images_to_process.append(tile)
            coords_list.append(coord)
        
    # Stack tensors
    tensors = []
    for image in images_to_process:
        tensors.append(transform(image))
        
    batch_tensor = torch.stack(tensors).to(device)
    
    # 2. Inference
    model.eval()
    with torch.no_grad():
        outputs = model(batch_tensor)
        probs = torch.softmax(outputs, dim=1)
        
    # 3. Aggregate Results and Draw Boxes
    classes = sorted(['fire', 'smoke', 'normal'])
    fire_idx = classes.index('fire')
    smoke_idx = classes.index('smoke')
    
    probs_np = probs.cpu().numpy() # Shape: (N_tiles, 3)
    
    # Strategy: Find single best bounding box
    
    final_probs = probs_np[0] # Default to full image
    draw = ImageDraw.Draw(img)
    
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
    
    # Decide what to draw and what final probs to return
    # Priority: Fire > Smoke
    
    detected_box = None
    box_color = None
    
    if best_fire_conf > 0.5:
        # If tile confidence is good, use tile box
        detected_box = best_fire_box
        box_color = "red"
        # Update final probs to the max fire tile
        # We need to find which tile gave this best_fire_conf
        # Since we just tracked the value, let's find the index
        tile_idx = probs_np[:, fire_idx].argmax()
        final_probs = probs_np[tile_idx]
        
    elif full_fire_conf > 0.5:
        # If no good tile but full image says fire, use full box
        detected_box = (0, 0, img.width, img.height)
        box_color = "red"
        final_probs = probs_np[0]
        
    elif best_smoke_conf > 0.5:
        detected_box = best_smoke_box
        box_color = "orange"
        tile_idx = probs_np[:, smoke_idx].argmax()
        final_probs = probs_np[tile_idx]
        
    elif full_smoke_conf > 0.5:
        detected_box = (0, 0, img.width, img.height)
        box_color = "orange"
        final_probs = probs_np[0]
        
    if detected_box and box_color:
        draw.rectangle(detected_box, outline=box_color, width=5)

    prob_dict = {classes[i]: float(final_probs[i]) for i in range(len(classes))}
    
    class_idx = final_probs.argmax()
    confidence = final_probs[class_idx]
    predicted_class = classes[class_idx]
    
    return predicted_class, confidence, prob_dict, img

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Fire/Smoke from Image (PyTorch)")
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth', help='Path to model file')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model name')
    parser.add_argument('--no_tiling', action='store_true', help='Disable tiling inference')
    
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Model not found at {args.model_path}")
        exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Model
    print(f"Loading model from {args.model_path}...")
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=False)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        exit(1)
        
    model = model.to(device)

    # Predict
    label, conf, probs, result_img = predict_image(model, args.image_path, args.img_size, device, use_tiling=not args.no_tiling)
    
    if label:
        print(f"\nPrediction Result:")
        print(f"------------------")
        print(f"Predicted Class: {label}")
        print(f"Confidence:      {conf:.4f}")
        print(f"------------------")
        print(f"All Probabilities:")
        for cls, prob in probs.items():
            print(f"  {cls}: {prob:.4f}")
            
        # Save result image
        save_path = "result.jpg"
        result_img.save(save_path)
        print(f"\nResult image saved to {save_path}")
