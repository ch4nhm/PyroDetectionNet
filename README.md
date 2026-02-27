# Fire and Smoke Detection Project

This project implements a deep learning model for detecting fire and smoke in images. It uses TensorFlow/Keras and Transfer Learning (EfficientNetB0, MobileNetV2, or ResNet50).

## Project Structure

```
D:\AIModel\
├── data/
│   ├── dataset.py       # Data loading and augmentation pipeline
├── models/
│   ├── model.py         # Model architecture definition
├── checkpoints/         # Saved models and weights
├── logs/                # TensorBoard logs
├── train.py             # Training script
├── evaluate.py          # Evaluation script
├── predict.py           # Single image inference script
├── api.py               # Flask API for inference
├── requirements.txt     # Dependencies
└── README.md            # Documentation
```

## Installation

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Data Preparation

1.  Organize your dataset in `D:\AIModel\img` with the following structure:
    ```
    img/
    ├── fire/
    │   ├── image1.jpg
    │   ├── ...
    ├── smoke/
    │   ├── image1.jpg
    │   ├── ...
    └── normal/
        ├── image1.jpg
        ├── ...
    ```
2.  The `data/dataset.py` script automatically handles splitting (80% train, 10% val, 10% test) and augmentation.

## Training

### Start Training
To train the model from scratch:
```bash
python train.py --epochs 50 --batch_size 32 --base_model efficientnetb0
```

Arguments:
- `--data_dir`: Path to image directory (default: `d:/AIModel/img`)
- `--img_size`: Image size (default: 224)
- `--epochs`: Number of epochs
- `--batch_size`: Batch size
- `--learning_rate`: Initial learning rate
- `--base_model`: `efficientnetb0` (default), `resnet50`, or `mobilenetv2`

### Incremental Training / Resuming
To continue training from the best checkpoint (e.g., after adding new images):
```bash
python train.py --resume --epochs 20
```
This will load weights from `checkpoints/best_model.h5` and continue training.

### Monitoring
Monitor training progress with TensorBoard:
```bash
tensorboard --logdir logs
```

## Evaluation

To evaluate the model on the test set and generate metrics/plots:
```bash
python evaluate.py --export_onnx
```
This will:
- Calculate Accuracy, Loss.
- Generate a Classification Report.
- Save `confusion_matrix.png` and `roc_curve.png`.
- Export the model to `checkpoints/model.onnx` if `--export_onnx` is used.

## Inference

### Single Image Prediction
```bash
python predict.py path/to/image.jpg
```

### API Usage
1.  Start the API server:
    ```bash
    python api.py
    ```
    The server runs on `http://localhost:5000`.

2.  Send a POST request to `/predict`:
    ```bash
    curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
    ```
    Response:
    ```json
    {
      "label": "fire",
      "confidence": 0.98
    }
    ```

## Model Details
- **Architecture**: Transfer Learning with GlobalAveragePooling, Dropout, and Dense layers.
- **Classes**: Fire, Smoke, Normal.
- **Optimization**: Adam optimizer, Categorical Crossentropy loss.
- **Callbacks**: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
