from flask import Flask, request, jsonify, send_from_directory, url_for
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
import io
import os
import numpy as np
import uuid
from models.model import FireSmokeModel

app = Flask(__name__)
model = None
device = None
IMG_SIZE = 224

# 静态文件配置：用于存储和提供预测结果图片
RESULT_FOLDER = os.path.join('static', 'results')
if not os.path.exists(RESULT_FOLDER):
    os.makedirs(RESULT_FOLDER)

app.config['RESULT_FOLDER'] = RESULT_FOLDER

def load_model():
    """
    加载训练好的 PyTorch 模型。
    在应用启动时调用一次。
    """
    global model, device
    # 检查是否有 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checkpoint_path = 'checkpoints/best_model.pth'
    
    # 检查模型权重文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Model checkpoint not found at {checkpoint_path}. Please train the model first.")
        return

    try:
        # 初始化模型架构 (默认使用 efficientnetb0，需与训练时保持一致)
        model = FireSmokeModel(num_classes=3, base_model_name='efficientnetb0', pretrained=False)
        # 加载权重
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model = model.to(device)
        model.eval() # 切换到评估模式
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

def get_image_tiles(img, tile_grid=(2, 2)):
    """
    将图像切割成多个瓦片 (Tiles)。
    用于切块推理，以提高小目标的检测能力。

    Args:
        img: PIL Image 对象。
        tile_grid: 切割网格 (行数, 列数)，默认 (2, 2)。

    Returns:
        list: 包含元组 (tile_image, (left, upper, right, lower)) 的列表。
    """
    tiles = []
    w, h = img.size
    rows, cols = tile_grid
    
    tile_w = w // cols
    tile_h = h // rows
    
    # 添加网格切块
    for i in range(rows):
        for j in range(cols):
            left = j * tile_w
            upper = i * tile_h
            right = left + tile_w
            lower = upper + tile_h
            tile = img.crop((left, upper, right, lower))
            tiles.append((tile, (left, upper, right, lower)))
            
    # 添加中心裁剪块 (Center Crop)
    center_w = w // 2
    center_h = h // 2
    half_tile_w = tile_w // 2
    half_tile_h = tile_h // 2
    
    # 第 5 个块：中心块
    if rows > 1 and cols > 1:
        left = center_w - half_tile_w
        upper = center_h - half_tile_h
        right = center_w + half_tile_w
        lower = center_h + half_tile_h
        center_tile = img.crop((left, upper, right, lower))
        tiles.append((center_tile, (left, upper, right, lower)))
        
    return tiles

def preprocess_images_tiled(image_bytes):
    """
    对上传的图片进行预处理，生成切块后的 Batch Tensor。

    Args:
        image_bytes: 图片文件的二进制数据。

    Returns:
        tuple: (batch_tensor, original_image, coords_list)
    """
    try:
        # 将二进制流转换为 PIL Image
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 定义转换操作
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 准备处理列表，始终包含完整原图 (索引 0)
        images_to_process = [image]
        coords_list = [None] # 原图没有相对于自身的裁剪坐标
        
        # 添加切块
        tiles_with_coords = get_image_tiles(image, tile_grid=(2, 2))
        for tile, coord in tiles_with_coords:
            images_to_process.append(tile)
            coords_list.append(coord)
        
        # 转换为 Tensor 列表
        tensors = []
        for img in images_to_process:
            tensors.append(transform(img))
            
        # 堆叠为一个 Batch Tensor
        return torch.stack(tensors), image, coords_list
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None, None

@app.route("/predict", methods=["POST"])
def predict():
    """
    预测接口。
    
    Method: POST
    Form-Data: file=<image_file>
    
    Returns:
        JSON: {
            "label": "fire", 
            "confidence": 0.98,
            "image_url": "http://.../static/results/..."
        }
    """
    global model, device
    
    # 确保模型已加载
    if model is None:
        load_model()
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500

    # 检查请求中是否包含文件
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        # 读取图片文件流
        image_bytes = file.read()
        
        # 预处理（包含切块逻辑）
        input_tensor, original_image, coords_list = preprocess_images_tiled(image_bytes)
        if input_tensor is None:
            return jsonify({"error": "Invalid image file"}), 400
            
        input_tensor = input_tensor.to(device)
        
        # 模型推理
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        # 聚合结果并绘制边框
        classes = sorted(['fire', 'smoke', 'normal'])
        fire_idx = classes.index('fire')
        smoke_idx = classes.index('smoke')
        
        probs_np = probs.cpu().numpy() # 形状: (切块数量, 3)
        
        draw = ImageDraw.Draw(original_image)
        
        # 策略：寻找所有切块中置信度最高的单一最佳边框
        
        best_fire_conf = 0.0
        best_fire_box = None
        
        best_smoke_conf = 0.0
        best_smoke_box = None
        
        # 检查所有切块 (从索引 1 开始，因为 0 是全图)
        for i in range(1, len(probs_np)):
            prob_fire = probs_np[i][fire_idx]
            prob_smoke = probs_np[i][smoke_idx]
            coord = coords_list[i]
            
            # 记录最高置信度的切块
            if prob_fire > best_fire_conf:
                best_fire_conf = prob_fire
                best_fire_box = coord
            
            if prob_smoke > best_smoke_conf:
                best_smoke_conf = prob_smoke
                best_smoke_box = coord
                
        # 同时检查全图 (索引 0)
        full_fire_conf = probs_np[0][fire_idx]
        full_smoke_conf = probs_np[0][smoke_idx]
        
        # 决策逻辑：决定绘制哪个框
        # 优先级：火焰 > 烟雾
        
        detected_box = None
        box_color = None
        
        final_probs = probs_np[0] # 默认使用全图预测结果
        
        if best_fire_conf > 0.5:
            # 如果某个局部切块高置信度检测到火，优先使用该切块
            detected_box = best_fire_box
            box_color = "red"
            # 更新最终概率为该最佳切块的概率
            tile_idx = probs_np[:, fire_idx].argmax()
            final_probs = probs_np[tile_idx]
        elif full_fire_conf > 0.5:
            # 如果切块没检测到，但全图检测到火，则标记全图
            detected_box = (0, 0, original_image.width, original_image.height)
            box_color = "red"
            final_probs = probs_np[0]
        elif best_smoke_conf > 0.5:
            # 如果没有火，但检测到烟雾
            detected_box = best_smoke_box
            box_color = "orange"
            tile_idx = probs_np[:, smoke_idx].argmax()
            final_probs = probs_np[tile_idx]
        elif full_smoke_conf > 0.5:
            detected_box = (0, 0, original_image.width, original_image.height)
            box_color = "orange"
            final_probs = probs_np[0]
            
        # 绘制边框
        if detected_box and box_color:
            draw.rectangle(detected_box, outline=box_color, width=5)

        # 保存图片到静态文件夹
        filename = f"{uuid.uuid4()}.jpg"
        filepath = os.path.join(app.config['RESULT_FOLDER'], filename)
        original_image.save(filepath, 'JPEG')
        
        # 生成图片访问 URL
        image_url = url_for('static', filename=f'results/{filename}', _external=True)
        
        # 获取最终分类结果
        class_idx = final_probs.argmax()
        confidence = float(final_probs[class_idx])
        label = classes[class_idx]
        
        return jsonify({
            "label": label,
            "confidence": confidence,
            "image_url": image_url
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    # host="0.0.0.0" 允许外部访问
    app.run(host="0.0.0.0", port=5000)
