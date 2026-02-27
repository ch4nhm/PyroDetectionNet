import argparse
import os
import torch
from torchvision import transforms
from PIL import Image
from models.model import FireSmokeModel

def predict_image(model, img_path, img_size=224, device='cpu'):
    """
    Predict class for a single image.
    
    Args:
        model: Loaded PyTorch model.
        img_path (str): Path to image.
        img_size (int): Image size.
        device (str): 'cpu' or 'cuda'.
        
    Returns:
        tuple: (Predicted Class, Confidence, Probability Dict)
    """
    # 1. Load and Preprocess Image
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, 0.0, {}

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device) # Add batch dimension
    
    # 2. Inference
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        
    # 3. Parse Results
    # Classes must match the sorted order in dataset.py
    classes = sorted(['fire', 'smoke', 'normal'])
    
    probs = probs.cpu().numpy()[0]
    
    prob_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}
    
    class_idx = probs.argmax()
    confidence = probs[class_idx]
    predicted_class = classes[class_idx]
    
    return predicted_class, confidence, prob_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Fire/Smoke from Image (PyTorch)")
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth', help='Path to model file')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model name')
    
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
    label, conf, probs = predict_image(model, args.image_path, args.img_size, device)
    
    if label:
        print(f"\nPrediction Result:")
        print(f"------------------")
        print(f"Predicted Class: {label}")
        print(f"Confidence:      {conf:.4f}")
        print(f"------------------")
        print(f"All Probabilities:")
        for cls, prob in probs.items():
            print(f"  {cls}: {prob:.4f}")
