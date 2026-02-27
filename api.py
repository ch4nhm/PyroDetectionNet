from flask import Flask, request, jsonify
import torch
from torchvision import transforms
from PIL import Image
import io
import os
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

def preprocess_image(image_bytes):
    """
    Preprocess image bytes for model input.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0) # Add batch dimension
        return image_tensor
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
        
        # Preprocess
        input_tensor = preprocess_image(image_bytes)
        if input_tensor is None:
            return jsonify({"error": "Invalid image file"}), 400
            
        input_tensor = input_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        # Parse results
        classes = sorted(['fire', 'smoke', 'normal'])
        probs_np = probs.cpu().numpy()[0]
        
        class_idx = probs_np.argmax()
        confidence = float(probs_np[class_idx])
        label = classes[class_idx]

        return jsonify({"label": label, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    # host="0.0.0.0" allows external access
    app.run(host="0.0.0.0", port=5000)
