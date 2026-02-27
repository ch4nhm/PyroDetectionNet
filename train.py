import argparse
import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from data.dataset import DataLoader
from models.model import ModelBuilder
from datetime import datetime

def train(args):
    """
    执行模型训练流程。
    
    Args:
        args: 命令行参数对象，包含训练配置（路径、超参数等）。
    """
    # 1. 设置路径
    data_dir = args.data_dir
    # 日志目录包含时间戳，方便区分不同实验
    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
    # 最佳模型保存路径
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.h5")
    
    # 2. 初始化数据加载器
    print("Initializing DataLoader...")
    loader = DataLoader(data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        # 获取训练、验证、测试生成器
        train_gen, val_gen, _ = loader.get_data_generators()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 3. 构建模型
    print("Building Model...")
    # 使用 ModelBuilder 构建基于迁移学习的模型
    builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name=args.base_model)
    model = builder.build()

    # 4. 断点续训 / 增量训练
    # 如果指定了 resume 且存在检查点，则加载权重继续训练
    if args.resume and os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        model.load_weights(checkpoint_path)
    
    # 5. 编译模型
    # 使用 Adam 优化器和分类交叉熵损失函数
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 6. 配置回调函数 (Callbacks)
    callbacks = [
        # ModelCheckpoint: 仅保存验证集准确率最高的模型
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
        
        # EarlyStopping: 如果验证集损失在 patience 个 epoch 内没有下降，则提前停止训练
        EarlyStopping(monitor='val_loss', patience=args.patience, restore_best_weights=True, verbose=1),
        
        # ReduceLROnPlateau: 如果验证集损失停滞，自动降低学习率，精细化搜索最优解
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1),
        
        # TensorBoard: 记录训练日志，用于可视化
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]

    # 7. 开始训练
    print("Starting training...")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    print("Training finished.")
    
    # 8. 保存最终模型（通常 best_model.h5 更好，但保留最终状态也很有用）
    final_model_path = os.path.join(args.checkpoint_dir, "final_model.h5")
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser(description="Train Fire and Smoke Detection Model")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size (width and height)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model (efficientnetb0, resnet50, mobilenetv2)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory to save TensorBoard logs')
    parser.add_argument('--resume', action='store_true', help='Resume training from best_model.h5')

    args = parser.parse_args()
    
    # 确保检查点目录存在
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
        
    train(args)
