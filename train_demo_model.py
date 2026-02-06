"""
🚀 Demo Training Script - Quick Model Training

Trains EfficientNet-B0 on demo dataset for quick testing (5-10 minutes)
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import from main training script
from train_advanced_model import *

# Override Config for demo
class DemoConfig(Config):
    """Demo training configuration - fast and lightweight"""
    
    # Paths - Use Demo Dataset
    BASE_DIR = Path(__file__).parent
    DATASET_DIR = BASE_DIR / "Demo_Dataset" / "processed"
    TRAIN_IMAGES = DATASET_DIR / "train"
    VAL_IMAGES = DATASET_DIR / "val"
    TRAIN_LABELS = DATASET_DIR / "train_labels.csv"
    VAL_LABELS = DATASET_DIR / "val_labels.csv"
    OUTPUT_DIR = BASE_DIR / "demo_models"
    
    # Model - Use lightweight EfficientNet-B0
    MODEL_NAME = 'efficientnet_b0'
    NUM_CLASSES = 6
    PRETRAINED = True
    USE_ATTENTION = False
    DUAL_PATH = False
    
    # Training - Fast settings for demo
    IMAGE_SIZE = 224  # Smaller for speed
    BATCH_SIZE = 16
    NUM_EPOCHS = 10  # Quick training
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    
    # Augmentation - Light for speed
    AUGMENTATION_LEVEL = 'light'
    
    # Preprocessing - Basic for speed
    PREPROCESS_METHOD = 'basic'
    
    # Optimization
    USE_MIXED_PRECISION = True
    GRADIENT_ACCUMULATION_STEPS = 1
    
    # Scheduler
    SCHEDULER_TYPE = 'onecycle'
    
    # Loss
    LOSS_TYPE = 'bce'  # Standard BCE for demo
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 5
    
    # Checkpointing
    SAVE_BEST_ONLY = True
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 2  # Reduced for demo

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 DEMO TRAINING - Quick Model Training")
    print("=" * 60)
    print("This is a DEMO using synthetic dataset")
    print("Training will complete in 5-10 minutes")
    print("=" * 60)
    print()
    
    # Create demo configuration
    config = DemoConfig()
    
    # Check if demo dataset exists
    if not config.DATASET_DIR.exists():
        print("❌ Demo dataset not found!")
        print("   Run: python create_demo_dataset.py")
        sys.exit(1)
    
    print("✅ Demo dataset found")
    print(f"   Location: {config.DATASET_DIR}")
    print()
    
    # Train model
    try:
        model, history = train_model(config)
        
        print("\n" + "=" * 60)
        print("🎉 DEMO TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Model saved to: {config.OUTPUT_DIR / 'best_model.pth'}")
        print()
        print("⚠️  NOTE: This model was trained on SYNTHETIC data")
        print("   For production, train on real VietAI dataset")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
