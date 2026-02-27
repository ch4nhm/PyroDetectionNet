import argparse
import os
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from data.dataset import DataLoader
from models.model import ModelBuilder
import tf2onnx

def evaluate(args):
    # Setup paths
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.h5")
    
    # Initialize DataLoader
    print("Initializing DataLoader...")
    loader = DataLoader(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        _, _, test_gen = loader.get_data_generators()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # Load Model
    print(f"Loading model from {checkpoint_path}...")
    try:
        model = tf.keras.models.load_model(checkpoint_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Attempting to build and load weights...")
        builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name=args.base_model)
        model = builder.build()
        model.load_weights(checkpoint_path)

    # Evaluate
    print("Evaluating on test set...")
    results = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")

    # Predictions
    print("Generating predictions...")
    y_pred_prob = model.predict(test_gen)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = test_gen.classes
    class_labels = list(test_gen.class_indices.keys())

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

    # ROC Curve (One-vs-Rest)
    # Since we have 3 classes, we can plot ROC for each class
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    n_classes = y_true_bin.shape[1]

    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_prob[:, i])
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

    # Export to ONNX
    if args.export_onnx:
        print("Exporting to ONNX...")
        spec = (tf.TensorSpec((None, args.img_size, args.img_size, 3), tf.float32, name="input"),)
        output_path = os.path.join(args.checkpoint_dir, "model.onnx")
        model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=output_path)
        print(f"Model exported to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Fire and Smoke Detection Model")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model name (for weight loading fallback)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory containing checkpoints')
    parser.add_argument('--export_onnx', action='store_true', help='Export model to ONNX format')

    args = parser.parse_args()
    evaluate(args)
