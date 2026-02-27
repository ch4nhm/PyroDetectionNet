import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from data.dataset import DataLoaderWrapper
from models.model import FireSmokeModel
from datetime import datetime
import copy
from tqdm import tqdm

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item()})
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def train(args):
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = SummaryWriter(log_dir=log_dir)
    
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)
    checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # 2. Data
    print("Initializing DataLoader...")
    loader_wrapper = DataLoaderWrapper(args.data_dir, img_size=(args.img_size, args.img_size), batch_size=args.batch_size)
    try:
        train_loader, val_loader, _ = loader_wrapper.get_data_loaders()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 3. Model
    print(f"Building Model ({args.base_model})...")
    model = FireSmokeModel(num_classes=3, base_model_name=args.base_model, pretrained=True)
    model = model.to(device)
    
    # Load weights if resuming
    if args.resume and os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # 4. Stage 1: Train Top Layers
    print("\n[Stage 1] Training Top Layers...")
    model.freeze_base_model()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        writer.add_scalar('Stage1/Train/Loss', train_loss, epoch)
        writer.add_scalar('Stage1/Train/Accuracy', train_acc, epoch)
        writer.add_scalar('Stage1/Val/Loss', val_loss, epoch)
        writer.add_scalar('Stage1/Val/Accuracy', val_acc, epoch)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  New best model saved with acc: {best_val_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= args.patience:
            print("Early stopping triggered in Stage 1")
            break
            
    # 5. Stage 2: Fine-tuning
    if args.fine_tune:
        print("\n[Stage 2] Fine-tuning Base Model...")
        
        # Load best weights from Stage 1
        if os.path.exists(checkpoint_path):
            print("Loading best weights from Stage 1...")
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            
        model.unfreeze_base_model()
        
        fine_tune_lr = args.learning_rate / 10.0
        print(f"Re-compiling optimizer with learning rate: {fine_tune_lr}")
        optimizer = optim.Adam(model.parameters(), lr=fine_tune_lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3)
        
        patience_counter = 0
        # Reset best_val_acc might be optional, but usually we want to improve upon previous stage
        # Keep best_val_acc from stage 1
        
        for epoch in range(args.fine_tune_epochs):
            current_epoch = args.epochs + epoch
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1}/{args.fine_tune_epochs} (Total {current_epoch+1}) - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            writer.add_scalar('Stage2/Train/Loss', train_loss, current_epoch)
            writer.add_scalar('Stage2/Train/Accuracy', train_acc, current_epoch)
            writer.add_scalar('Stage2/Val/Loss', val_loss, current_epoch)
            writer.add_scalar('Stage2/Val/Accuracy', val_acc, current_epoch)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  New best model saved with acc: {best_val_acc:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= args.patience + 5: # Slightly more patience for fine-tuning
                print("Early stopping triggered in Stage 2")
                break

    print("Training process completed.")
    final_model_path = os.path.join(args.checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to {final_model_path}")
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fire and Smoke Detection Model (PyTorch)")
    parser.add_argument('--data_dir', type=str, default='d:/AIModel/img', help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, default=224, help='Image size (width and height)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for Stage 1 (Top Layers)')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--base_model', type=str, default='efficientnetb0', help='Base model (efficientnetb0, resnet50, mobilenetv2)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs', help='Directory to save TensorBoard logs')
    parser.add_argument('--resume', action='store_true', help='Resume training from best_model.pth')
    
    # Fine-tuning params
    parser.add_argument('--fine_tune', action='store_true', default=True, help='Whether to perform fine-tuning')
    parser.add_argument('--no_fine_tune', action='store_false', dest='fine_tune', help='Disable fine-tuning')
    parser.add_argument('--fine_tune_epochs', type=int, default=20, help='Number of additional epochs for fine-tuning')

    args = parser.parse_args()
    
    train(args)
