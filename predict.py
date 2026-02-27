import argparse
import os
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
from models.model import FireSmokeModel
import numpy as np

def get_image_tiles(img, tile_grid=(2, 2)):
    """
    将图像切割成多个瓦片 (Tiles)。
    用于切块推理，以提高小目标的检测能力。

    Args:
        img: PIL Image 对象。
        tile_grid: 切割网格 (行数, 列数)，默认 (2, 2)。

    Returns:
        list: 包含元组 (tile_image, (left, upper, right, lower)) 的列表。
              tile_image 是切割后的 PIL Image，后面是它在原图中的坐标。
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
    # 目的：捕捉位于网格分割线上的物体，防止物体被切断导致识别失败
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

def predict_image(model, img_path, img_size=224, device='cpu', use_tiling=True):
    """
    对单张图片进行预测，支持切块推理以增强小目标检测。
    
    Args:
        model: 已加载的 PyTorch 模型。
        img_path (str): 图片文件路径。
        img_size (int): 模型输入图片尺寸。
        device (str): 设备 'cpu' 或 'cuda'。
        use_tiling (bool): 是否使用切块推理策略。
        
    Returns:
        tuple: (预测类别, 置信度, 概率字典, 绘制了结果框的图片对象)
    """
    # 1. 加载图片
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return None, 0.0, {}, None

    # 定义预处理转换
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 准备批处理列表
    images_to_process = [img] # 始终包含完整原图 (索引 0)
    coords_list = [None]      # 原图没有相对于自身的裁剪坐标
    
    if use_tiling:
        # 添加 2x2 网格切块 + 中心切块
        tiles_with_coords = get_image_tiles(img, tile_grid=(2, 2))
        for tile, coord in tiles_with_coords:
            images_to_process.append(tile)
            coords_list.append(coord)
        
    # 堆叠为 Tensor
    tensors = []
    for image in images_to_process:
        tensors.append(transform(image))
        
    # 转换为 Batch Tensor 并移动到设备
    batch_tensor = torch.stack(tensors).to(device)
    
    # 2. 推理 (Inference)
    model.eval()
    with torch.no_grad():
        outputs = model(batch_tensor)
        probs = torch.softmax(outputs, dim=1)
        
    # 3. 聚合结果并绘制边框
    # 类别顺序必须与 dataset.py 中一致 (字母顺序)
    classes = sorted(['fire', 'smoke', 'normal'])
    fire_idx = classes.index('fire')
    smoke_idx = classes.index('smoke')
    
    probs_np = probs.cpu().numpy() # 形状: (切块数量, 3)
    
    # 策略：寻找所有切块中置信度最高的单一最佳边框
    
    final_probs = probs_np[0] # 默认使用全图预测结果
    draw = ImageDraw.Draw(img)
    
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
    
    # 决策逻辑：决定绘制哪个框，以及最终返回哪个概率
    # 优先级：火焰 > 烟雾
    
    detected_box = None
    box_color = None
    
    if best_fire_conf > 0.5:
        # 如果某个局部切块高置信度检测到火，优先使用该切块
        detected_box = best_fire_box
        box_color = "red"
        # 更新最终概率为该最佳切块的概率
        tile_idx = probs_np[:, fire_idx].argmax()
        final_probs = probs_np[tile_idx]
        
    elif full_fire_conf > 0.5:
        # 如果切块没检测到，但全图检测到火，则标记全图
        detected_box = (0, 0, img.width, img.height)
        box_color = "red"
        final_probs = probs_np[0]
        
    elif best_smoke_conf > 0.5:
        # 如果没有火，但检测到烟雾
        detected_box = best_smoke_box
        box_color = "orange"
        tile_idx = probs_np[:, smoke_idx].argmax()
        final_probs = probs_np[tile_idx]
        
    elif full_smoke_conf > 0.5:
        detected_box = (0, 0, img.width, img.height)
        box_color = "orange"
        final_probs = probs_np[0]
        
    # 绘制边框
    if detected_box and box_color:
        draw.rectangle(detected_box, outline=box_color, width=5)

    # 构建返回结果
    prob_dict = {classes[i]: float(final_probs[i]) for i in range(len(classes))}
    
    class_idx = final_probs.argmax()
    confidence = final_probs[class_idx]
    predicted_class = classes[class_idx]
    
    return predicted_class, confidence, prob_dict, img

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Fire/Smoke from Image (PyTorch)")
    parser.add_argument('image_path', type=str, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth', help='Path to model file')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model name')
    parser.add_argument('--no_tiling', action='store_true', help='Disable tiling inference')
    
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Model not found at {args.model_path}")
        exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    print(f"Loading model from {args.model_path}...")
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=False)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        exit(1)
        
    model = model.to(device)

    # 执行预测
    label, conf, probs, result_img = predict_image(model, args.image_path, args.img_size, device, use_tiling=not args.no_tiling)
    
    if label:
        print(f"\nPrediction Result:")
        print(f"------------------")
        print(f"Predicted Class: {label}")
        print(f"Confidence:      {conf:.4f}")
        print(f"------------------")
        print(f"All Probabilities:")
        for cls, prob in probs.items():
            print(f"  {cls}: {prob:.4f}")
            
        # 保存结果图片
        save_path = "result.jpg"
        result_img.save(save_path)
        print(f"\nResult image saved to {save_path}")
