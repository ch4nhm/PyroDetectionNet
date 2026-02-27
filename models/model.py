import torch
import torch.nn as nn
from torchvision import models

class FireSmokeModel(nn.Module):
    """
    火灾和烟雾检测模型类。
    基于迁移学习，支持 EfficientNetB0, ResNet50, MobileNetV2 等预训练骨干网络。
    """
    def __init__(self, num_classes=3, base_model_name='efficientnetb0', pretrained=True):
        """
        初始化模型。

        Args:
            num_classes (int): 分类数量 (默认为3: fire, smoke, normal)。
            base_model_name (str): 骨干网络名称 ('efficientnetb0', 'resnet50', 'mobilenetv2')。
            pretrained (bool): 是否加载 ImageNet 预训练权重。
        """
        super(FireSmokeModel, self).__init__()
        self.base_model_name = base_model_name.lower()
        
        # 1. 加载预训练骨干网络 (Base Model)
        if self.base_model_name == 'efficientnetb0':
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.base_model = models.efficientnet_b0(weights=weights)
            # 获取分类器的输入特征维度
            in_features = self.base_model.classifier[1].in_features
            # 将原始分类器替换为 Identity (恒等映射)，以便我们获取特征向量而不是分类结果
            self.base_model.classifier = nn.Identity()
            
        elif self.base_model_name == 'resnet50':
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.base_model = models.resnet50(weights=weights)
            in_features = self.base_model.fc.in_features
            # ResNet 的全连接层名为 fc
            self.base_model.fc = nn.Identity()
            
        elif self.base_model_name == 'mobilenetv2':
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.base_model = models.mobilenet_v2(weights=weights)
            in_features = self.base_model.classifier[1].in_features
            self.base_model.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported base model: {self.base_model_name}")
            
        # 2. 定义自定义分类头 (Classifier Head)
        # 这是一个多层感知机 (MLP)，用于将提取的特征映射到最终的类别
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),  # 批归一化，加速收敛
            nn.Dropout(0.5),              # Dropout 层，防止过拟合
            nn.Linear(in_features, 128),  # 降维到 128
            nn.ReLU(),                    # 激活函数
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)   # 最终输出层，输出 num_classes 个 logits
        )

    def forward(self, x):
        """
        前向传播函数。

        Args:
            x (Tensor): 输入图像张量 (Batch_Size, 3, H, W)。

        Returns:
            Tensor: 模型输出的 Logits (Batch_Size, num_classes)。
        """
        # 通过骨干网络提取特征
        x = self.base_model(x)
        # 通过自定义分类头进行分类
        x = self.classifier(x)
        return x
        
    def freeze_base_model(self):
        """
        冻结骨干网络的参数。
        在迁移学习的第一阶段使用，仅训练分类头，防止破坏预训练权重。
        """
        for param in self.base_model.parameters():
            param.requires_grad = False
            
    def unfreeze_base_model(self):
        """
        解冻骨干网络的所有参数。
        在迁移学习的第二阶段（微调）使用，允许整个网络进行微调。
        """
        for param in self.base_model.parameters():
            param.requires_grad = True
