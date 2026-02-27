import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, ResNet50V2, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model

class ModelBuilder:
    def __init__(self, input_shape=(224, 224, 3), num_classes=3, base_model_name='efficientnetb0'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.base_model_name = base_model_name.lower()

    def build(self):
        if self.base_model_name == 'efficientnetb0':
            base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=self.input_shape)
        elif self.base_model_name == 'resnet50':
            base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=self.input_shape)
        elif self.base_model_name == 'mobilenetv2':
            base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=self.input_shape)
        else:
            raise ValueError(f"Unsupported base model: {self.base_model_name}")

        # Freeze the base model initially
        base_model.trainable = False

        # Make sure BatchNormalization layers are kept frozen during initial training to avoid destroying statistics
        # But when base_model.trainable = False, its layers are recursively non-trainable, including BN.
        # This is correct for transfer learning.

        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)  # Dropout to prevent overfitting
        
        # Add a dense layer
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)

        predictions = Dense(self.num_classes, activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)
        
        return model

    @staticmethod
    def unfreeze_base_model(model, num_layers=50):
        """
        Unfreeze the last n layers of the base model for fine-tuning.
        """
        # Strategy:
        # 1. Calculate the starting index for unfreezing
        total_layers = len(model.layers)
        unfreeze_start_index = total_layers - num_layers
        if unfreeze_start_index < 0:
            unfreeze_start_index = 0
        
        print(f"Fine-tuning: Unfreezing last {num_layers} layers (from index {unfreeze_start_index} of {total_layers})...")

        for i, layer in enumerate(model.layers):
            if i < unfreeze_start_index:
                layer.trainable = False
            else:
                # Keep BatchNormalization layers frozen!
                if isinstance(layer, BatchNormalization):
                    layer.trainable = False
                else:
                    layer.trainable = True
                    
        return model
