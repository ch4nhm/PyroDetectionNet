import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from data.dataset import DataLoaderWrapper
from models.model import FireSmokeModel
from datetime import datetime
import copy
from tqdm import tqdm

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    训练一个 Epoch 的函数。

    Args:
        model: PyTorch 模型。
        loader: 训练集 DataLoader。
        criterion: 损失函数。
        optimizer: 优化器。
        device: 设备 (CPU/GPU)。

    Returns:
        tuple: (平均损失, 平均准确率)
    """
    model.train() # 切换到训练模式 (启用 Dropout 和 BatchNorm 更新)
    running_loss = 0.0
    correct = 0
    total = 0
    
    # 使用 tqdm 显示进度条
    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        # 将数据移动到指定设备
        images, labels = images.to(device), labels.to(device)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(images)
        
        # 计算损失
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        
        # 参数更新
        optimizer.step()
        
        # 统计损失
        running_loss += loss.item() * images.size(0)
        
        # 统计准确率
        _, predicted = torch.max(outputs.data, 1) # 获取预测概率最大的类别索引
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 更新进度条显示的当前损失
        pbar.set_postfix({'loss': loss.item()})
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    """
    验证模型性能的函数。

    Args:
        model: PyTorch 模型。
        loader: 验证集 DataLoader。
        criterion: 损失函数。
        device: 设备 (CPU/GPU)。

    Returns:
        tuple: (平均损失, 平均准确率)
    """
    model.eval() # 切换到评估模式 (禁用 Dropout 和 BatchNorm 更新)
    running_loss = 0.0
    correct = 0
    total = 0
    
    # 禁用梯度计算，节省显存并加速
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def train(args):
    """
    主训练循环，包含两个阶段：
    1. 训练顶层分类器 (Stage 1)
    2. 微调基础模型 (Stage 2, 可选)
    """
    # 1. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 设置日志目录，包含时间戳以便区分实验
    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
    # 初始化 TensorBoard Writer
    writer = SummaryWriter(log_dir=log_dir)
    
    # 确保检查点保存目录存在
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
    # 最佳模型保存路径
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # 2. 准备数据
    print("Initializing DataLoader...")
    loader_wrapper = DataLoaderWrapper(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        # 获取训练集和验证集加载器
        train_loader, val_loader, _ = loader_wrapper.get_data_loaders()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 3. 构建模型
    print(f"Building Model ({args.base_model})...")
    # 初始化模型，加载 ImageNet 预训练权重
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=True)
    model = model.to(device)
    
    # 如果指定了 --resume，尝试加载之前的最佳模型继续训练
    if args.resume and os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # 4. 阶段一：训练顶层分类器 (Training Top Layers)
    print("\n[Stage 1] Training Top Layers...")
    # 冻结骨干网络，只训练分类头
    model.freeze_base_model()
    
    # 定义损失函数：交叉熵损失 (适用于多分类)
    criterion = nn.CrossEntropyLoss()
    # 定义优化器：Adam
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    best_val_acc = 0.0
    patience_counter = 0 # 用于早停 (Early Stopping)
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # 记录到 TensorBoard
        writer.add_scalar('Stage1/Train/Loss', train_loss, epoch)
        writer.add_scalar('Stage1/Train/Accuracy', train_acc, epoch)
        writer.add_scalar('Stage1/Val/Loss', val_loss, epoch)
        writer.add_scalar('Stage1/Val/Accuracy', val_acc, epoch)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  New best model saved with acc: {best_val_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            
        # 早停检查
        if patience_counter >= args.patience:
            print("Early stopping triggered in Stage 1")
            break
            
    # 5. 阶段二：微调基础模型 (Fine-tuning)
    # 仅当 --fine_tune 启用时执行
    if args.fine_tune:
        print("\n[Stage 2] Fine-tuning Base Model...")
        
        # 重新加载第一阶段的最佳权重，作为微调的起点
        if os.path.exists(checkpoint_path):
            print("Loading best weights from Stage 1...")
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            
        # 解冻所有层，允许骨干网络参数更新
        model.unfreeze_base_model()
        
        # 使用更小的学习率 (通常为初始学习率的 1/10)
        fine_tune_lr = args.learning_rate / 10.0
        print(f"Re-compiling optimizer with learning rate: {fine_tune_lr}")
        
        # 重新初始化优化器
        optimizer = optim.Adam(model.parameters(), lr=fine_tune_lr)
        
        # 学习率调度器：当验证集损失不再下降时，降低学习率
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3)
        
        patience_counter = 0
        # 保持 best_val_acc 延续自第一阶段
        
        for epoch in range(args.fine_tune_epochs):
            current_epoch = args.epochs + epoch # 累计 Epoch 数，用于 TensorBoard 显示连续曲线
            
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            # 更新学习率
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1}/{args.fine_tune_epochs} (Total {current_epoch+1}) - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            writer.add_scalar('Stage2/Train/Loss', train_loss, current_epoch)
            writer.add_scalar('Stage2/Train/Accuracy', train_acc, current_epoch)
            writer.add_scalar('Stage2/Val/Loss', val_loss, current_epoch)
            writer.add_scalar('Stage2/Val/Accuracy', val_acc, current_epoch)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  New best model saved with acc: {best_val_acc:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                
            # 微调阶段稍微增加一点耐心值
            if patience_counter >= args.patience + 5: 
                print("Early stopping triggered in Stage 2")
                break

    print("Training process completed.")
    
    # 保存最终模型 (无论是否最佳)
    final_model_path = os.path.join(args.checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    # 关闭 TensorBoard Writer
    writer.close()

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Train Fire and Smoke Detection Model (PyTorch)")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size (width and height)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for Stage 1 (Top Layers)')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model (efficientnetb0, resnet50, mobilenetv2)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory to save TensorBoard logs')
    parser.add_argument('--resume', action='store_true', help='Resume training from best_model.pth')
    
    # Fine-tuning 参数
    parser.add_argument('--fine_tune', action='store_true', default=True, help='Whether to perform fine-tuning')
    parser.add_argument('--no_fine_tune', action='store_false', dest='fine_tune', help='Disable fine-tuning')
    parser.add_argument('--fine_tune_epochs', type=int, default=20, help='Number of additional epochs for fine-tuning')

    args = parser.parse_args()
    
    train(args)
