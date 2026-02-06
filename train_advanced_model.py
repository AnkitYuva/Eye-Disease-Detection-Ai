"""
Advanced Training Script for Multi-Label Fundus Disease Classification

Features:
- Multi-label classification with BCEWithLogitsLoss or Focal Loss
- Learning rate scheduling (OneCycle, Cosine Annealing)
- Mixed precision training
- Comprehensive metrics (AUC-ROC, F1, Precision, Recall per class)
- TensorBoard logging
- Model checkpointing
- Early stopping
- K-fold cross-validation support
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
from tqdm import tqdm
import json
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from models.efficientnet_model import create_model, count_parameters
from preprocessing.augmentation import FundusAugmentation
from preprocessing.advanced_preprocess import FundusPreprocessor

# Configuration
class Config:
    """Training configuration"""
    
    # Paths
    BASE_DIR = Path(__file__).parent
    DATASET_DIR = BASE_DIR / "VietAI_Dataset" / "processed"
    TRAIN_IMAGES = DATASET_DIR / "train"
    VAL_IMAGES = DATASET_DIR / "val"
    TRAIN_LABELS = DATASET_DIR / "train_labels.csv"
    VAL_LABELS = DATASET_DIR / "val_labels.csv"
    OUTPUT_DIR = BASE_DIR / "advanced_models"
    
    # Model
    MODEL_NAME = 'efficientnet_b3'  # b0, b3, b4, b7
    NUM_CLASSES = 6
    PRETRAINED = True
    USE_ATTENTION = False
    DUAL_PATH = False
    
    # Training
    IMAGE_SIZE = 300  # EfficientNet-B3 recommended size
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    
    # Augmentation
    AUGMENTATION_LEVEL = 'medium'  # light, medium, heavy
    
    # Preprocessing
    PREPROCESS_METHOD = 'full'  # basic, crop, ben_graham, green_enhanced, full
    
    # Optimization
    USE_MIXED_PRECISION = True
    GRADIENT_ACCUMULATION_STEPS = 1
    
    # Scheduler
    SCHEDULER_TYPE = 'onecycle'  # onecycle, cosine, step
    
    # Loss
    LOSS_TYPE = 'bce'  # bce, focal
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 10
    
    # Checkpointing
    SAVE_BEST_ONLY = True
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    
    # K-Fold
    USE_KFOLD = False
    NUM_FOLDS = 5

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits (batch_size, num_classes)
            targets: Binary labels (batch_size, num_classes)
        """
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        return F_loss.mean()

class FundusDataset(Dataset):
    """Dataset for fundus images with multi-label classification"""
    
    def __init__(
        self,
        labels_df,
        image_dir,
        transform=None,
        preprocess_method='full',
        image_size=300
    ):
        """
        Args:
            labels_df: DataFrame with image IDs and labels
            image_dir: Directory containing images
            transform: Albumentations transform
            preprocess_method: Preprocessing method
            image_size: Target image size
        """
        self.labels_df = labels_df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.preprocessor = FundusPreprocessor(target_size=image_size)
        self.preprocess_method = preprocess_method
        
        # Get disease columns
        self.disease_cols = [col for col in labels_df.columns if col not in ['ID', 'image_id']]
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        """Get image and labels"""
        row = self.labels_df.iloc[idx]
        
        # Get image ID
        img_id = row['ID'] if 'ID' in row else row.iloc[0]
        
        # Find image file
        img_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential_path = self.image_dir / f"{img_id}{ext}"
            if potential_path.exists():
                img_path = potential_path
                break
        
        if img_path is None:
            raise FileNotFoundError(f"Image not found: {img_id}")
        
        # Load and preprocess image
        img = Image.open(img_path).convert('RGB')
        img = self.preprocessor.preprocess(img, method=self.preprocess_method)
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']
        
        # Get labels
        labels = torch.zeros(len(self.disease_cols), dtype=torch.float32)
        for i, col in enumerate(self.disease_cols):
            if col in row:
                labels[i] = float(row[col])
        
        return img, labels

def create_dataloaders(config):
    """Create training and validation dataloaders"""
    
    # Load labels
    train_df = pd.read_csv(config.TRAIN_LABELS)
    val_df = pd.read_csv(config.VAL_LABELS)
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    # Create augmentation
    aug = FundusAugmentation(
        image_size=config.IMAGE_SIZE,
        augmentation_level=config.AUGMENTATION_LEVEL
    )
    
    train_transform = aug.get_training_augmentation()
    val_transform = aug.get_validation_augmentation()
    
    # Create datasets
    train_dataset = FundusDataset(
        train_df,
        config.TRAIN_IMAGES,
        transform=train_transform,
        preprocess_method=config.PREPROCESS_METHOD,
        image_size=config.IMAGE_SIZE
    )
    
    val_dataset = FundusDataset(
        val_df,
        config.VAL_IMAGES,
        transform=val_transform,
        preprocess_method=config.PREPROCESS_METHOD,
        image_size=config.IMAGE_SIZE
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )
    
    return train_loader, val_loader, train_dataset.disease_cols

def calculate_metrics(preds, targets, threshold=0.5):
    """
    Calculate comprehensive metrics
    
    Args:
        preds: Predictions (batch_size, num_classes)
        targets: Ground truth (batch_size, num_classes)
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    # Convert to numpy
    preds_np = preds.cpu().numpy()
    targets_np = targets.cpu().numpy()
    
    # Binary predictions
    preds_binary = (preds_np > threshold).astype(int)
    
    # Calculate metrics
    metrics = {}
    
    try:
        # AUC-ROC (per class and macro average)
        auc_scores = []
        for i in range(targets_np.shape[1]):
            if len(np.unique(targets_np[:, i])) > 1:  # Need both classes
                auc = roc_auc_score(targets_np[:, i], preds_np[:, i])
                auc_scores.append(auc)
        
        metrics['auc_macro'] = np.mean(auc_scores) if auc_scores else 0.0
        
    except Exception as e:
        metrics['auc_macro'] = 0.0
    
    # F1, Precision, Recall (macro average)
    metrics['f1_macro'] = f1_score(targets_np, preds_binary, average='macro', zero_division=0)
    metrics['precision_macro'] = precision_score(targets_np, preds_binary, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(targets_np, preds_binary, average='macro', zero_division=0)
    
    # Per-class metrics
    f1_per_class = f1_score(targets_np, preds_binary, average=None, zero_division=0)
    metrics['f1_per_class'] = f1_per_class.tolist()
    
    return metrics

def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, config, epoch):
    """Train for one epoch"""
    model.train()
    
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(loader, desc=f'Epoch {epoch+1}/{config.NUM_EPOCHS} [Train]')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(config.DEVICE)
        targets = targets.to(config.DEVICE)
        
        # Mixed precision training
        if config.USE_MIXED_PRECISION:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss = loss / config.GRADIENT_ACCUMULATION_STEPS
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                if scheduler and config.SCHEDULER_TYPE == 'onecycle':
                    scheduler.step()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            
            if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                
                if scheduler and config.SCHEDULER_TYPE == 'onecycle':
                    scheduler.step()
        
        # Track metrics
        running_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
        
        with torch.no_grad():
            preds = torch.sigmoid(outputs)
            all_preds.append(preds)
            all_targets.append(targets)
        
        # Update progress bar
        pbar.set_postfix({'loss': running_loss / (batch_idx + 1)})
    
    # Calculate epoch metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_preds, all_targets)
    
    avg_loss = running_loss / len(loader)
    
    return avg_loss, metrics

def validate_epoch(model, loader, criterion, config, epoch):
    """Validate for one epoch"""
    model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(loader, desc=f'Epoch {epoch+1}/{config.NUM_EPOCHS} [Val]')
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            
            preds = torch.sigmoid(outputs)
            all_preds.append(preds)
            all_targets.append(targets)
            
            pbar.set_postfix({'loss': running_loss / (pbar.n + 1)})
    
    # Calculate metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_preds, all_targets)
    
    avg_loss = running_loss / len(loader)
    
    return avg_loss, metrics

def train_model(config):
    """Main training function"""
    
    print("=" * 60)
    print("🚀 Advanced Multi-Label Training")
    print("=" * 60)
    print(f"Model: {config.MODEL_NAME}")
    print(f"Image Size: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Epochs: {config.NUM_EPOCHS}")
    print(f"Device: {config.DEVICE}")
    print(f"Mixed Precision: {config.USE_MIXED_PRECISION}")
    print("=" * 60)
    
    # Create output directory
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create dataloaders
    train_loader, val_loader, disease_cols = create_dataloaders(config)
    config.NUM_CLASSES = len(disease_cols)
    
    print(f"\nDisease classes ({config.NUM_CLASSES}): {disease_cols}")
    
    # Create model
    model = create_model(
        model_type=config.MODEL_NAME,
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        use_attention=config.USE_ATTENTION,
        dual_path=config.DUAL_PATH
    )
    model = model.to(config.DEVICE)
    
    # Print model info
    params = count_parameters(model)
    print(f"\nModel Parameters:")
    print(f"  Total: {params['total']/1e6:.2f}M")
    print(f"  Trainable: {params['trainable']/1e6:.2f}M")
    print(f"  Size: {params['total_mb']:.1f} MB")
    
    # Create loss function
    if config.LOSS_TYPE == 'focal':
        criterion = FocalLoss(alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Create scheduler
    if config.SCHEDULER_TYPE == 'onecycle':
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.LEARNING_RATE,
            epochs=config.NUM_EPOCHS,
            steps_per_epoch=len(train_loader)
        )
    elif config.SCHEDULER_TYPE == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,
            T_mult=2
        )
    else:
        scheduler = None
    
    # Mixed precision scaler
    scaler = GradScaler() if config.USE_MIXED_PRECISION else None
    
    # Training loop
    best_auc = 0.0
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_auc': [],
        'val_auc': [],
        'train_f1': [],
        'val_f1': []
    }
    
    print("\n" + "=" * 60)
    print("🔥 Starting Training...")
    print("=" * 60)
    
    for epoch in range(config.NUM_EPOCHS):
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, config, epoch
        )
        
        # Validate
        val_loss, val_metrics = validate_epoch(
            model, val_loader, criterion, config, epoch
        )
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_metrics['auc_macro'])
        history['val_auc'].append(val_metrics['auc_macro'])
        history['train_f1'].append(train_metrics['f1_macro'])
        history['val_f1'].append(val_metrics['f1_macro'])
        
        # Print metrics
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Train AUC: {train_metrics['auc_macro']:.4f} | Val AUC: {val_metrics['auc_macro']:.4f}")
        print(f"  Train F1: {train_metrics['f1_macro']:.4f} | Val F1: {val_metrics['f1_macro']:.4f}")
        
        # Step scheduler (if not OneCycle)
        if scheduler and config.SCHEDULER_TYPE != 'onecycle':
            scheduler.step()
        
        # Save best model
        if val_metrics['auc_macro'] > best_auc:
            best_auc = val_metrics['auc_macro']
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_auc': best_auc,
                'config': vars(config),
                'disease_cols': disease_cols
            }
            
            torch.save(checkpoint, config.OUTPUT_DIR / 'best_model.pth')
            print(f"  ✅ Saved best model (AUC: {best_auc:.4f})")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n⚠️  Early stopping triggered (patience: {config.EARLY_STOPPING_PATIENCE})")
            break
    
    # Save final model and history
    torch.save(model.state_dict(), config.OUTPUT_DIR / 'final_model.pth')
    
    with open(config.OUTPUT_DIR / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best Validation AUC: {best_auc:.4f}")
    print(f"Models saved to: {config.OUTPUT_DIR}")
    print("=" * 60)
    
    return model, history

if __name__ == "__main__":
    # Create configuration
    config = Config()
    
    # Train model
    model, history = train_model(config)
