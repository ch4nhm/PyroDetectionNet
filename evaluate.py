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
    评估模型性能，生成评估报告和图表，并可选导出 ONNX 模型。
    """
    # 检查是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 最佳模型权重文件路径
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # 1. 初始化数据加载器 (只使用测试集)
    print("Initializing DataLoader...")
    loader_wrapper = DataLoaderWrapper(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        # 获取测试集 DataLoader
        _, _, test_loader = loader_wrapper.get_data_loaders()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 2. 加载模型
    print(f"Loading model from {checkpoint_path}...")
    # 初始化模型架构
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=False)
    try:
        # 加载权重
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return
        
    # 移动模型到设备
    model = model.to(device)
    # 切换到评估模式
    model.eval()

    # 3. 在测试集上评估
    print("Evaluating on test set...")
    criterion = nn.CrossEntropyLoss()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    # 禁用梯度计算
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 使用 Softmax 获取概率分布
            probs = torch.softmax(outputs, dim=1)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 收集所有批次的结果
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算整体指标
    test_loss = running_loss / total
    test_acc = correct / total
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    # 4. 生成分类报告 (包含 Precision, Recall, F1-Score)
    class_labels = loader_wrapper.classes # ['fire', 'normal', 'smoke'] (sorted)
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_labels))

    # 5. 绘制混淆矩阵 (Confusion Matrix)
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    # 使用 Seaborn 绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

    # 6. 绘制 ROC 曲线 (多分类使用 One-vs-Rest 策略)
    # 将标签二值化，例如 0 -> [1, 0, 0], 1 -> [0, 1, 0]
    y_true_bin = label_binarize(all_labels, classes=[0, 1, 2])
    all_probs = np.array(all_probs)
    n_classes = y_true_bin.shape[1]

    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        # 计算每一类的 FPR 和 TPR
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve of class {class_labels[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2) # 绘制对角线 (随机猜测线)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    print("ROC curve saved to roc_curve.png")

    # 7. 导出为 ONNX 格式 (可选)
    if args.export_onnx:
        print("Exporting to ONNX...")
        output_path = os.path.join(args.checkpoint_dir, "model.onnx")
        
        # 创建一个虚拟输入张量，用于追踪模型图
        dummy_input = torch.randn(1, 3, args.img_size, args.img_size, device=device)
        
        torch.onnx.export(model,               # 要导出的模型
                          dummy_input,         # 模型输入
                          output_path,         # 保存路径
                          export_params=True,  # 是否在模型文件中存储权重
                          opset_version=11,    # ONNX 版本
                          do_constant_folding=True,  # 是否执行常量折叠优化
                          input_names = ['input'],   # 输入节点名称
                          output_names = ['output'], # 输出节点名称
                          dynamic_axes={'input' : {0 : 'batch_size'},    # 支持动态 batch size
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
