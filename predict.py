import argparse
import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from models.model import ModelBuilder

def predict_image(model, img_path, img_size=224):
    """
    对单张图片进行预测。
    
    Args:
        model: 已加载的 Keras 模型。
        img_path (str): 图片路径。
        img_size (int): 图片尺寸。
        
    Returns:
        tuple: (预测类别名称, 置信度, 完整概率分布字典)
    """
    # 1. 加载和预处理图片
    img = image.load_img(img_path, target_size=(img_size, img_size))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) # 增加 batch 维度: (224, 224, 3) -> (1, 224, 224, 3)
    # x = x / 255.0 # 移除归一化，EfficientNet 期望 [0, 255]

    # 2. 模型推理
    preds = model.predict(x)
    
    # 类别映射
    # 注意: 这里的顺序必须与训练时 ImageDataGenerator 生成的 class_indices 一致
    # 默认是按字母顺序排序: fire, normal, smoke
    classes = ['fire', 'normal', 'smoke'] 
    
    # 构建概率分布字典
    prob_dict = {classes[i]: float(preds[0][i]) for i in range(len(classes))}
    
    class_idx = np.argmax(preds[0]) # 获取概率最高的索引
    confidence = preds[0][class_idx] # 获取置信度
    predicted_class = classes[class_idx]
    
    return predicted_class, confidence, prob_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Fire/Smoke from Image")
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.h5', help='Path to model file')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Model not found at {args.model_path}")
        exit(1)

    # 加载模型
    try:
        model = tf.keras.models.load_model(args.model_path)
    except:
        # 如果直接加载失败，尝试重建架构并加载权重
        print("Loading model weights into architecture...")
        # 假设使用的是默认的 efficientnetb0，如果训练时用了别的，这里需要修改或添加参数
        builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name='efficientnetb0') 
        model = builder.build()
        model.load_weights(args.model_path)

    # 执行预测
    label, conf, probs = predict_image(model, args.image_path, args.img_size)
    
    print(f"\nPrediction Result:")
    print(f"------------------")
    print(f"Predicted Class: {label}")
    print(f"Confidence:      {conf:.4f}")
    print(f"------------------")
    print(f"All Probabilities:")
    for cls, prob in probs.items():
        print(f"  {cls}: {prob:.4f}")
