import argparse
import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from data.dataset import DataLoader
from models.model import ModelBuilder
from datetime import datetime

def train(args):
    # Setup paths
    data_dir = args.data_dir
    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.h5")
    
    # Initialize DataLoader
    print("Initializing DataLoader...")
    loader = DataLoader(data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        train_gen, val_gen, _ = loader.get_data_generators()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # Initialize Model
    print("Building Model...")
    builder = ModelBuilder(input_shape=(args.img_size, args.img_size, 3), num_classes=3, base_model_name=args.base_model)
    model = builder.build()

    # Load weights if resuming or incremental training
    if args.resume and os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        model.load_weights(checkpoint_path)
    
    # Compile Model
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(monitor='val_loss', patience=args.patience, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1),
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]

    # Train
    print("Starting training...")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    print("Training finished.")
    
    # Save final model
    final_model_path = os.path.join(args.checkpoint_dir, "final_model.h5")
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fire and Smoke Detection Model")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size (width and height)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model (efficientnetb0, resnet50, mobilenetv2)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory to save TensorBoard logs')
    parser.add_argument('--resume', action='store_true', help='Resume training from best_model.h5')

    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
        
    train(args)
