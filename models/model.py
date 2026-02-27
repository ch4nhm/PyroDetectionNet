import torch
import torch.nn as nn
from torchvision import models

class FireSmokeModel(nn.Module):
    def __init__(self, num_classes=3, base_model_name='efficientnetb0', pretrained=True):
        super(FireSmokeModel, self).__init__()
        self.base_model_name = base_model_name.lower()
        
        if self.base_model_name == 'efficientnetb0':
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.base_model = models.efficientnet_b0(weights=weights)
            in_features = self.base_model.classifier[1].in_features
            # Replace classifier with Identity to get features
            self.base_model.classifier = nn.Identity()
            
        elif self.base_model_name == 'resnet50':
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.base_model = models.resnet50(weights=weights)
            in_features = self.base_model.fc.in_features
            # Replace fc with Identity
            self.base_model.fc = nn.Identity()
            
        elif self.base_model_name == 'mobilenetv2':
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.base_model = models.mobilenet_v2(weights=weights)
            in_features = self.base_model.classifier[1].in_features
            # Replace classifier with Identity
            self.base_model.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported base model: {self.base_model_name}")
            
        # Custom head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(0.5),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Base model output
        x = self.base_model(x)
        # Classifier output
        x = self.classifier(x)
        return x
        
    def freeze_base_model(self):
        for param in self.base_model.parameters():
            param.requires_grad = False
            
    def unfreeze_base_model(self):
        """
        Unfreeze all layers of the base model for fine-tuning.
        """
        for param in self.base_model.parameters():
            param.requires_grad = True
