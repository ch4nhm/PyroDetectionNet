from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from models.model import ModelBuilder
import os

app = Flask(__name__)
model = None
IMG_SIZE = 224

def load_model():
    """
    加载训练好的模型。在应用启动时调用。
    """
    global model
    checkpoint_path = 'checkpoints/best_model.h5'
    try:
        # 尝试加载完整模型
        model = tf.keras.models.load_model(checkpoint_path)
    except:
        print("Loading model weights into architecture...")
        # 如果直接加载失败，则构建架构并加载权重
        # 默认假设使用 EfficientNetB0
        builder = ModelBuilder(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=3, base_model_name='efficientnetb0')
        model = builder.build()
        model.load_weights(checkpoint_path)
    print("Model loaded.")

def preprocess_image(image, target_size):
    """
    对上传的图片进行预处理，使其符合模型输入要求。
    
    Args:
        image (PIL.Image): PIL 图片对象。
        target_size (tuple): 目标尺寸 (224, 224)。
        
    Returns:
        np.array: 预处理后的 numpy 数组，形状为 (1, 224, 224, 3)。
    """
    # 确保图片为 RGB 模式 (处理 PNG 透明通道或灰度图)
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # 调整尺寸
    image = image.resize(target_size)
    
    # 转换为数组
    image_array = np.array(image)
    
    # 增加 batch 维度
    image_array = np.expand_dims(image_array, axis=0)
    
    # 移除归一化，EfficientNet 期望 [0, 255]
    # image_array = image_array / 255.0
    return image_array

@app.route("/predict", methods=["POST"])
def predict():
    """
    预测接口。
    
    Method: POST
    Form-Data: file=<image_file>
    
    Returns:
        JSON: {"label": "fire", "confidence": 0.98}
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        # 读取图片文件流
        image_data = Image.open(io.BytesIO(file.read()))
        
        # 预处理
        processed_image = preprocess_image(image_data, target_size=(IMG_SIZE, IMG_SIZE))
        
        # 推理
        preds = model.predict(processed_image)
        
        # 结果解析
        # 类别列表 (需与训练时一致)
        classes = ['fire', 'normal', 'smoke'] 
        class_idx = np.argmax(preds[0])
        confidence = float(preds[0][class_idx])
        label = classes[class_idx]

        return jsonify({"label": label, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # 检查模型是否存在
    if not os.path.exists('checkpoints/best_model.h5'):
        print("Warning: Model checkpoint not found. Please train the model first.")
    else:
        load_model()
    
    # 启动 Flask 服务
    # host="0.0.0.0" 允许外部访问
    app.run(host="0.0.0.0", port=5000)
