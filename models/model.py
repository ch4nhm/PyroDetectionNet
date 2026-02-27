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

        # Freeze the base model
        base_model.trainable = False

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
    def unfreeze_base_model(model, num_layers=20):
        """
        Unfreeze the last n layers of the base model for fine-tuning.
        """
        # Find the base model layer (usually the first layer in Functional API models if not nested)
        # However, in the structure above, 'model' is the full model. 
        # We need to iterate through layers and unfreeze specific ones.
        
        # Simple approach: unfreeze all, then freeze first N
        # Better approach: find the base model index or iterate
        
        # Assuming the base model is the first part of the graph.
        # We can just iterate through layers.
        
        # Let's unfreeze the last num_layers
        for layer in model.layers[-num_layers:]:
            if not isinstance(layer, BatchNormalization):
                layer.trainable = True
        
        return model
