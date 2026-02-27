# 烟火与烟雾检测项目 (PyTorch)

本项目实现了一个基于深度学习的图像识别模型，用于检测图像中的火焰和烟雾。项目采用 PyTorch 框架，并利用迁移学习技术（支持 EfficientNetB0, MobileNetV2, 或 ResNet50）。

## 项目结构

```
D:\AIModel\
├── data/
│   ├── dataset.py       # 数据加载、预处理与增强管道 (PyTorch Dataset)
├── models/
│   ├── model.py         # 模型架构定义 (PyTorch Module)
├── checkpoints/         # 存放保存的模型和权重
├── logs/                # TensorBoard 日志
├── utils/
│   ├── download_images.py # 图片下载工具
├── train.py             # 训练脚本
├── evaluate.py          # 评估脚本
├── predict.py           # 单张图片推理脚本
├── api.py               # 基于 Flask 的推理 API
├── requirements.txt     # 项目依赖
└── README.md            # 项目文档
```

## 安装说明

1.  **安装依赖**：
    ```bash
    pip install -r requirements.txt
    ```
    > 注意: 请根据您的 CUDA 版本安装对应的 PyTorch 版本。详情请访问 [pytorch.org](https://pytorch.org/)。

## 数据准备

1.  请按照以下结构整理您的数据集到 `D:\AIModel\img` 目录：
    ```
    img/
    ├── fire/       # 火焰图片
    │   ├── image1.jpg
    │   ├── ...
    ├── smoke/      # 烟雾图片
    │   ├── image1.jpg
    │   ├── ...
    └── normal/     # 正常场景图片
        ├── image1.jpg
        ├── ...
    ```
    > **提示**: 您可以使用 `py utils/download_images.py` 自动下载训练数据。

2.  `data/dataset.py` 脚本会自动处理数据集划分（默认比例：80% 训练集, 10% 验证集, 10% 测试集）以及数据增强。

## 训练流程

### 开始训练
从头开始训练模型（包含两个阶段：1. 训练顶层分类器 2. 微调基础模型，以获得更高精度）：
```bash
python train.py --epochs 20 --fine_tune --fine_tune_epochs 20 --batch_size 32 --base_model efficientnetb0
```

参数说明：
- `--data_dir`: 图片数据目录路径 (默认: `d:/AIModel/img`)
- `--img_size`: 图片尺寸 (默认: 224)
- `--epochs`: 第一阶段（顶层）训练轮数 (默认: 20)
- `--fine_tune`: 开启微调模式 (默认: True)
- `--fine_tune_epochs`: 第二阶段（微调）训练轮数 (默认: 20)
- `--batch_size`: 批次大小
- `--learning_rate`: 初始学习率
- `--base_model`: 基础模型选择，可选 `efficientnetb0` (默认), `resnet50`, 或 `mobilenetv2`

### 增量训练 / 断点续训
如果需要从最佳检查点继续训练（例如添加了新图片后）：
```bash
py train.py --resume --epochs 20
```
该命令会自动加载 `checkpoints/best_model.pth` 中的权重并继续训练。

### 训练监控
使用 TensorBoard 监控训练进度：
```bash
tensorboard --logdir logs
```

## 模型评估

在测试集上评估模型并生成指标/图表：
```bash
py evaluate.py --export_onnx
```
该脚本将执行以下操作：
- 计算准确率 (Accuracy) 和损失值 (Loss)。
- 生成分类报告 (Classification Report)。
- 保存混淆矩阵图表 (`confusion_matrix.png`) 和 ROC 曲线 (`roc_curve.png`)。
- 如果使用了 `--export_onnx` 参数，会将模型导出为 `checkpoints/model.onnx`。

## 推理与使用

### 单张图片预测
```bash
py predict.py path/to/image.jpg
```

### API 服务
1.  启动 API 服务器：
    ```bash
    py api.py
    ```
    服务器将在 `http://localhost:5000` 运行。

2.  发送 POST 请求进行预测：
    ```bash
    curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
    ```
    返回结果示例：
    ```json
    {
      "label": "fire",
      "confidence": 0.98
    }
    ```

## 模型详情
- **架构**: 基于迁移学习 (EfficientNet, ResNet, MobileNet)，后端添加了 BatchNorm, Dropout 层和全连接 (Linear) 层。
- **类别**: Fire (火焰), Smoke (烟雾), Normal (正常)。
- **优化器**: Adam。
- **损失函数**: Cross Entropy Loss (交叉熵)。
- **训练策略**: 
    - 阶段一：冻结骨干网络，仅训练分类头。
    - 阶段二：解冻骨干网络，使用较小学习率微调。
- **回调**: 
    - EarlyStopping (早停): 防止过拟合。
    - Model Checkpointing (模型检查点): 保存最佳模型。
    - ReduceLROnPlateau (学习率衰减): 动态调整学习率。
