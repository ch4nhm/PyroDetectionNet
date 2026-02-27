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
    """
    评估模型性能，生成评估报告和图表，并可选导出 ONNX 模型。
    """
    # 路径设置
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.h5")
    
    # 1. 初始化数据加载器 (只使用测试集)
    print("Initializing DataLoader...")
    loader = DataLoader(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        # 我们只需要测试集生成器
        _, _, test_gen = loader.get_data_generators()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 2. 加载模型
    print(f"Loading model from {checkpoint_path}...")
    try:
        # 尝试直接加载完整模型
        model = tf.keras.models.load_model(checkpoint_path)
    except Exception as e:
        print(f"Failed to load model directly: {e}")
        print("Attempting to build architecture and load weights...")
        # 如果直接加载失败（例如自定义层问题），则重新构建架构并加载权重
        builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name=args.base_model)
        model = builder.build()
        model.load_weights(checkpoint_path)

    # 3. 基础评估 (Loss, Accuracy)
    print("Evaluating on test set...")
    results = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")

    # 4. 生成详细预测结果
    print("Generating predictions...")
    # predict 返回的是概率分布
    y_pred_prob = model.predict(test_gen)
    # 取概率最大的索引作为预测类别
    y_pred = np.argmax(y_pred_prob, axis=1)
    # 获取真实标签
    y_true = test_gen.classes
    # 获取类别名称映射 (例如 ['fire', 'normal', 'smoke'])
    class_labels = list(test_gen.class_indices.keys())

    # 5. 生成分类报告 (精确率, 召回率, F1分数)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    # 6. 绘制混淆矩阵 (Confusion Matrix)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

    # 7. 绘制 ROC 曲线 (多分类使用 One-vs-Rest 策略)
    from sklearn.preprocessing import label_binarize
    # 将标签二值化
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    n_classes = y_true_bin.shape[1]

    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        # 计算每一类的 FPR 和 TPR
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve of class {class_labels[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2) # 对角线
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    print("ROC curve saved to roc_curve.png")

    # 8. 导出为 ONNX 格式 (可选)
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
