import argparse
import os
import torch
from torchvision import transforms
from PIL import Image
from models.model import FireSmokeModel
import numpy as np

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
        tuple: (Predicted Class, Confidence, Probability Dict)
    """
    # 1. Load Image
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, 0.0, {}

    # Define transform
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Prepare batch of images
    images_to_process = [img] # Always include full image
    
    if use_tiling:
        # Add 2x2 grid tiles + center crop
        tiles = get_image_tiles(img, tile_grid=(2, 2))
        images_to_process.extend(tiles)
        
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
        
    # 3. Aggregate Results
    # Strategy: Max pooling over the batch (if any tile shows fire, it's fire)
    # Classes: ['fire', 'normal', 'smoke'] (sorted)
    classes = sorted(['fire', 'smoke', 'normal'])
    fire_idx = classes.index('fire')
    smoke_idx = classes.index('smoke')
    
    probs_np = probs.cpu().numpy() # Shape: (N_tiles, 3)
    
    # Get the max probability for each class across all tiles
    max_probs = np.max(probs_np, axis=0)
    
    # For 'normal', we should be conservative (min probability of normal across tiles? No.)
    # Better strategy: 
    # If any tile has high confidence for Fire or Smoke, pick that.
    # Otherwise, average or pick full image result.
    
    # Let's find the tile with the highest confidence for Fire or Smoke
    best_fire_prob = probs_np[:, fire_idx].max()
    best_smoke_prob = probs_np[:, smoke_idx].max()
    
    # Heuristic: If fire > 0.5, predict fire. If smoke > 0.5, predict smoke.
    # Priority: Fire > Smoke > Normal
    
    final_probs = probs_np[0] # Default to full image
    
    if best_fire_prob > 0.5:
        # Find the tile that predicted fire
        tile_idx = probs_np[:, fire_idx].argmax()
        final_probs = probs_np[tile_idx]
        print(f"DEBUG: Fire detected in tile {tile_idx} with prob {best_fire_prob:.4f}")
    elif best_smoke_prob > 0.5:
        tile_idx = probs_np[:, smoke_idx].argmax()
        final_probs = probs_np[tile_idx]
        print(f"DEBUG: Smoke detected in tile {tile_idx} with prob {best_smoke_prob:.4f}")
    else:
        # Fallback to full image (index 0) or average
        final_probs = probs_np[0]
        
    prob_dict = {classes[i]: float(final_probs[i]) for i in range(len(classes))}
    
    class_idx = final_probs.argmax()
    confidence = final_probs[class_idx]
    predicted_class = classes[class_idx]
    
    return predicted_class, confidence, prob_dict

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
    label, conf, probs = predict_image(model, args.image_path, args.img_size, device, use_tiling=not args.no_tiling)
    
    if label:
        print(f"\nPrediction Result:")
        print(f"------------------")
        print(f"Predicted Class: {label}")
        print(f"Confidence:      {conf:.4f}")
        print(f"------------------")
        print(f"All Probabilities:")
        for cls, prob in probs.items():
            print(f"  {cls}: {prob:.4f}")
