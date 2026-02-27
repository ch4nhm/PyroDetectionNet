import argparse
import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from data.dataset import DataLoaderWrapper
from models.model import FireSmokeModel
from sklearn.preprocessing import label_binarize

def evaluate(args):
    """
    Evaluate model performance and optionally export to ONNX.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # 1. Initialize DataLoader (Test set only)
    print("Initializing DataLoader...")
    loader_wrapper = DataLoaderWrapper(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        _, _, test_loader = loader_wrapper.get_data_loaders()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 2. Load Model
    print(f"Loading model from {checkpoint_path}...")
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=False)
    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return
        
    model = model.to(device)
    model.eval()

    # 3. Evaluate
    print("Evaluating on test set...")
    criterion = nn.CrossEntropyLoss()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Softmax for probabilities
            probs = torch.softmax(outputs, dim=1)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    test_loss = running_loss / total
    test_acc = correct / total
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    # 4. Generate Reports
    class_labels = loader_wrapper.classes # ['fire', 'normal', 'smoke'] (sorted)
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_labels))

    # 5. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

    # 6. ROC Curve
    y_true_bin = label_binarize(all_labels, classes=[0, 1, 2])
    all_probs = np.array(all_probs)
    n_classes = y_true_bin.shape[1]

    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve of class {class_labels[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    print("ROC curve saved to roc_curve.png")

    # 7. Export to ONNX
    if args.export_onnx:
        print("Exporting to ONNX...")
        output_path = os.path.join(args.checkpoint_dir, "model.onnx")
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, args.img_size, args.img_size, device=device)
        
        torch.onnx.export(model,               # model being run
                          dummy_input,         # model input (or a tuple for multiple inputs)
                          output_path,         # where to save the model (can be a file or file-like object)
                          export_params=True,  # store the trained parameter weights inside the model file
                          opset_version=11,    # the ONNX version to export the model to
                          do_constant_folding=True,  # whether to execute constant folding for optimization
                          input_names = ['input'],   # the model's input names
                          output_names = ['output'], # the model's output names
                          dynamic_axes={'input' : {0 : 'batch_size'},    # variable length axes
                                        'output' : {0 : 'batch_size'}})
                                        
        print(f"Model exported to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Fire and Smoke Detection Model (PyTorch)")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model name')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory containing checkpoints')
    parser.add_argument('--export_onnx', action='store_true', help='Export model to ONNX format')

    args = parser.parse_args()
    evaluate(args)
