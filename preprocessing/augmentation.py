"""
Advanced Data Augmentation for Fundus Images

Implements comprehensive augmentation strategies:
- Geometric transformations
- Color augmentations
- Advanced techniques (Mixup, Cutmix)
- Multi-label balancing
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image

class FundusAugmentation:
    """Advanced augmentation pipeline for fundus images"""
    
    def __init__(self, image_size=512, augmentation_level='medium'):
        """
        Initialize augmentation pipeline
        
        Args:
            image_size: Target image size
            augmentation_level: 'light', 'medium', or 'heavy'
        """
        self.image_size = image_size
        self.augmentation_level = augmentation_level
        
    def get_training_augmentation(self):
        """
        Get training augmentation pipeline
        
        Returns:
            Albumentations Compose object
        """
        if self.augmentation_level == 'light':
            return self._light_augmentation()
        elif self.augmentation_level == 'medium':
            return self._medium_augmentation()
        elif self.augmentation_level == 'heavy':
            return self._heavy_augmentation()
        else:
            raise ValueError(f"Unknown augmentation level: {self.augmentation_level}")
    
    def get_validation_augmentation(self):
        """
        Get validation augmentation (minimal)
        
        Returns:
            Albumentations Compose object
        """
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])
    
    def _light_augmentation(self):
        """Light augmentation for quick training"""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            
            # Geometric
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            
            # Color
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0.1,
                p=0.3
            ),
            
            # Normalize and convert to tensor
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])
    
    def _medium_augmentation(self):
        """Medium augmentation (recommended)"""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.15,
                rotate_limit=45,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.5
            ),
            
            # Optical distortions
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.1, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.1, p=1.0),
                A.ElasticTransform(alpha=1, sigma=50, p=1.0),
            ], p=0.3),
            
            # Color augmentations
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=15,
                val_shift_limit=10,
                p=0.5
            ),
            A.CLAHE(clip_limit=2.0, p=0.3),
            
            # Blur and noise
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MedianBlur(blur_limit=3, p=1.0),
            ], p=0.2),
            
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.2),
            
            # Coarse dropout (random erasing)
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=8,
                min_width=8,
                fill_value=0,
                p=0.3
            ),
            
            # Normalize and convert to tensor
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])
    
    def _heavy_augmentation(self):
        """Heavy augmentation for maximum diversity"""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=180, border_mode=cv2.BORDER_CONSTANT, value=0, p=0.7),
            A.ShiftScaleRotate(
                shift_limit=0.15,
                scale_limit=0.2,
                rotate_limit=45,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.6
            ),
            
            # Optical distortions
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.2, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.2, p=1.0),
                A.ElasticTransform(alpha=1, sigma=50, p=1.0),
            ], p=0.5),
            
            # Color augmentations
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.6
            ),
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=20,
                val_shift_limit=15,
                p=0.6
            ),
            A.CLAHE(clip_limit=4.0, p=0.4),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            
            # Blur and noise
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MedianBlur(blur_limit=5, p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.3),
            
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            ], p=0.3),
            
            # Coarse dropout (random erasing)
            A.CoarseDropout(
                max_holes=12,
                max_height=48,
                max_width=48,
                min_holes=1,
                min_height=8,
                min_width=8,
                fill_value=0,
                p=0.4
            ),
            
            # Cutout
            A.Cutout(
                num_holes=8,
                max_h_size=32,
                max_w_size=32,
                fill_value=0,
                p=0.3
            ),
            
            # Normalize and convert to tensor
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])

def mixup_data(x, y, alpha=0.2):
    """
    Apply Mixup augmentation
    
    Args:
        x: Input images (batch)
        y: Input labels (batch)
        alpha: Mixup parameter
        
    Returns:
        Mixed inputs, pairs of targets, and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=1.0):
    """
    Apply CutMix augmentation
    
    Args:
        x: Input images (batch)
        y: Input labels (batch)
        alpha: CutMix parameter
        
    Returns:
        Mixed inputs, pairs of targets, and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    
    # Get random box
    _, _, H, W = x.size()
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    # Uniform random center
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Apply cutmix
    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    
    # Adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    y_a, y_b = y, y[index]
    
    return x, y_a, y_b, lam

# Import torch for mixup/cutmix
try:
    import torch
except ImportError:
    print("Warning: PyTorch not installed. Mixup/Cutmix will not be available.")

if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("🎨 Advanced Fundus Image Augmentation")
    print("=" * 60)
    
    # Create augmentation pipeline
    aug = FundusAugmentation(image_size=512, augmentation_level='medium')
    
    # Get training augmentation
    train_transform = aug.get_training_augmentation()
    
    print("\n✅ Training augmentation pipeline created")
    print(f"   Image size: 512x512")
    print(f"   Augmentation level: medium")
    print(f"   Number of transforms: {len(train_transform.transforms)}")
    
    # Test on sample image
    from pathlib import Path
    base_dir = Path(__file__).parent.parent
    test_image_dir = base_dir / "TEST"
    
    if test_image_dir.exists():
        test_images = list(test_image_dir.glob("*.png")) + list(test_image_dir.glob("*.jpg"))
        
        if test_images:
            test_image = test_images[0]
            print(f"\n📸 Testing on: {test_image.name}")
            
            # Load and augment
            img = cv2.imread(str(test_image))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Apply augmentation multiple times
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx in range(6):
                augmented = train_transform(image=img)['image']
                
                # Convert tensor back to numpy for visualization
                if isinstance(augmented, torch.Tensor):
                    # Denormalize
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    augmented = augmented.numpy().transpose(1, 2, 0)
                    augmented = std * augmented + mean
                    augmented = np.clip(augmented, 0, 1)
                
                axes[idx].imshow(augmented)
                axes[idx].set_title(f'Augmentation {idx+1}', fontweight='bold')
                axes[idx].axis('off')
            
            plt.suptitle('Augmentation Examples', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            output_path = base_dir / "augmentation_examples.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"✅ Examples saved to: {output_path}")
            plt.close()
    
    print("\n" + "=" * 60)
    print("📖 Usage Example:")
    print("=" * 60)
    print("""
from preprocessing.augmentation import FundusAugmentation

# Create augmentation
aug = FundusAugmentation(image_size=512, augmentation_level='medium')

# Get transforms
train_transform = aug.get_training_augmentation()
val_transform = aug.get_validation_augmentation()

# Apply to image
augmented = train_transform(image=image)
    """)
