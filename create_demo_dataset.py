"""
🎯 Demo Dataset Creator

Creates a small synthetic dataset for immediate testing and training
without requiring Kaggle API or external downloads.

This allows you to:
1. Test the complete pipeline immediately
2. Verify all code works correctly
3. Train a demo model in minutes
4. Later switch to real VietAI dataset
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm
import random

class DemoDatasetCreator:
    """Create synthetic fundus-like images for demo purposes"""
    
    def __init__(self, output_dir="Demo_Dataset", num_train=200, num_val=50):
        self.output_dir = Path(output_dir)
        self.num_train = num_train
        self.num_val = num_val
        
        # Disease classes (same as VietAI)
        self.diseases = [
            'Diabetic_Retinopathy',
            'Opacity',
            'Glaucoma',
            'Macular_Edema',
            'Macular_Degeneration',
            'Retinal_Vascular_Occlusion'
        ]
        
        # Create directories
        self.train_dir = self.output_dir / "processed" / "train"
        self.val_dir = self.output_dir / "processed" / "val"
        
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.val_dir.mkdir(parents=True, exist_ok=True)
    
    def create_synthetic_fundus(self, image_id, diseases_present):
        """
        Create a synthetic fundus-like image
        
        Args:
            image_id: Image identifier
            diseases_present: List of disease indices present
            
        Returns:
            PIL Image
        """
        # Create circular fundus-like image
        size = 512
        img = Image.new('RGB', (size, size), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)
        
        # Draw circular fundus background (reddish-brown)
        center = size // 2
        radius = int(size * 0.45)
        
        # Base color varies slightly
        base_r = random.randint(120, 160)
        base_g = random.randint(40, 80)
        base_b = random.randint(20, 50)
        
        # Draw main circle
        draw.ellipse(
            [center - radius, center - radius, center + radius, center + radius],
            fill=(base_r, base_g, base_b)
        )
        
        # Add optic disc (bright spot)
        disc_x = center + random.randint(-50, 50)
        disc_y = center + random.randint(-50, 50)
        disc_radius = random.randint(40, 60)
        draw.ellipse(
            [disc_x - disc_radius, disc_y - disc_radius, 
             disc_x + disc_radius, disc_y + disc_radius],
            fill=(255, 200, 150)
        )
        
        # Add blood vessels (darker lines)
        for _ in range(random.randint(8, 15)):
            start_angle = random.uniform(0, 2 * np.pi)
            length = random.randint(100, 200)
            start_x = disc_x
            start_y = disc_y
            end_x = int(start_x + length * np.cos(start_angle))
            end_y = int(start_y + length * np.sin(start_angle))
            
            draw.line(
                [(start_x, start_y), (end_x, end_y)],
                fill=(base_r - 40, base_g - 20, base_b - 10),
                width=random.randint(2, 5)
            )
        
        # Add disease-specific features
        if 0 in diseases_present:  # Diabetic Retinopathy
            # Add small red dots (microaneurysms)
            for _ in range(random.randint(10, 30)):
                x = center + random.randint(-radius, radius)
                y = center + random.randint(-radius, radius)
                r = random.randint(2, 5)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(200, 0, 0))
        
        if 1 in diseases_present:  # Opacity
            # Add cloudy patches
            for _ in range(random.randint(3, 8)):
                x = center + random.randint(-radius, radius)
                y = center + random.randint(-radius, radius)
                r = random.randint(20, 50)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(200, 200, 200, 128))
        
        if 2 in diseases_present:  # Glaucoma
            # Enlarge optic disc (cupping)
            draw.ellipse(
                [disc_x - disc_radius - 10, disc_y - disc_radius - 10,
                 disc_x + disc_radius + 10, disc_y + disc_radius + 10],
                fill=(255, 220, 180)
            )
        
        if 3 in diseases_present:  # Macular Edema
            # Add yellowish deposits in macula
            macula_x = center - 80
            macula_y = center
            for _ in range(random.randint(5, 15)):
                x = macula_x + random.randint(-30, 30)
                y = macula_y + random.randint(-30, 30)
                r = random.randint(3, 8)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(255, 255, 100))
        
        if 4 in diseases_present:  # Macular Degeneration
            # Add drusen (yellow spots)
            for _ in range(random.randint(10, 25)):
                x = center + random.randint(-100, 100)
                y = center + random.randint(-100, 100)
                r = random.randint(2, 6)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(255, 255, 150))
        
        if 5 in diseases_present:  # Retinal Vascular Occlusion
            # Add hemorrhages (dark red patches)
            for _ in range(random.randint(3, 8)):
                x = center + random.randint(-radius, radius)
                y = center + random.randint(-radius, radius)
                r = random.randint(10, 25)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(100, 0, 0))
        
        # Add some noise for realism
        img_array = np.array(img)
        noise = np.random.normal(0, 10, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        return img
    
    def create_dataset(self):
        """Create complete demo dataset"""
        print("=" * 60)
        print("🎨 Creating Demo Dataset")
        print("=" * 60)
        print(f"Training images: {self.num_train}")
        print(f"Validation images: {self.num_val}")
        print(f"Output directory: {self.output_dir}")
        print()
        
        # Create training set
        print("Creating training images...")
        train_labels = []
        
        for i in tqdm(range(self.num_train)):
            # Randomly select diseases (multi-label)
            num_diseases = random.choices([0, 1, 2, 3], weights=[0.3, 0.4, 0.2, 0.1])[0]
            diseases_present = random.sample(range(len(self.diseases)), num_diseases) if num_diseases > 0 else []
            
            # Create image
            img = self.create_synthetic_fundus(f"train_{i:04d}", diseases_present)
            
            # Save image
            img_path = self.train_dir / f"train_{i:04d}.png"
            img.save(img_path)
            
            # Create label row
            label_row = {'ID': f"train_{i:04d}"}
            for j, disease in enumerate(self.diseases):
                label_row[disease] = 1 if j in diseases_present else 0
            train_labels.append(label_row)
        
        # Create validation set
        print("\nCreating validation images...")
        val_labels = []
        
        for i in tqdm(range(self.num_val)):
            # Randomly select diseases
            num_diseases = random.choices([0, 1, 2, 3], weights=[0.3, 0.4, 0.2, 0.1])[0]
            diseases_present = random.sample(range(len(self.diseases)), num_diseases) if num_diseases > 0 else []
            
            # Create image
            img = self.create_synthetic_fundus(f"val_{i:04d}", diseases_present)
            
            # Save image
            img_path = self.val_dir / f"val_{i:04d}.png"
            img.save(img_path)
            
            # Create label row
            label_row = {'ID': f"val_{i:04d}"}
            for j, disease in enumerate(self.diseases):
                label_row[disease] = 1 if j in diseases_present else 0
            val_labels.append(label_row)
        
        # Save labels
        train_df = pd.DataFrame(train_labels)
        val_df = pd.DataFrame(val_labels)
        
        train_df.to_csv(self.output_dir / "processed" / "train_labels.csv", index=False)
        val_df.to_csv(self.output_dir / "processed" / "val_labels.csv", index=False)
        
        print("\n✅ Labels saved")
        
        # Create statistics
        stats = {
            'total_images': self.num_train + self.num_val,
            'train_images': self.num_train,
            'val_images': self.num_val,
            'num_classes': len(self.diseases),
            'disease_classes': self.diseases,
            'train_distribution': {
                disease: int(train_df[disease].sum()) 
                for disease in self.diseases
            },
            'val_distribution': {
                disease: int(val_df[disease].sum()) 
                for disease in self.diseases
            },
            'multi_label_cases': {
                'train': int((train_df[self.diseases].sum(axis=1) > 1).sum()),
                'val': int((val_df[self.diseases].sum(axis=1) > 1).sum())
            },
            'dataset_type': 'DEMO (Synthetic)',
            'note': 'This is a synthetic demo dataset for testing. For production, use real VietAI dataset.'
        }
        
        with open(self.output_dir / "processed" / "dataset_statistics.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("\n" + "=" * 60)
        print("✅ Demo Dataset Created Successfully!")
        print("=" * 60)
        print(f"\nDataset Statistics:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Training: {stats['train_images']}")
        print(f"  Validation: {stats['val_images']}")
        print(f"  Disease classes: {stats['num_classes']}")
        print(f"\nDisease Distribution (Training):")
        for disease, count in stats['train_distribution'].items():
            print(f"  {disease}: {count}")
        print(f"\nMulti-label cases:")
        print(f"  Training: {stats['multi_label_cases']['train']}")
        print(f"  Validation: {stats['multi_label_cases']['val']}")
        print()
        print("⚠️  NOTE: This is a DEMO dataset with synthetic images.")
        print("   For production use, configure Kaggle API and download VietAI dataset.")
        print("=" * 60)
        
        return stats

if __name__ == "__main__":
    print("🎨 Demo Dataset Creator")
    print("Creates synthetic fundus-like images for immediate testing\n")
    
    creator = DemoDatasetCreator(
        output_dir="Demo_Dataset",
        num_train=200,  # Small dataset for quick training
        num_val=50
    )
    
    stats = creator.create_dataset()
    
    print("\n✅ Ready to train!")
    print("   Run: python train_advanced_model.py")
    print("   (Update Config to use 'Demo_Dataset' instead of 'VietAI_Dataset')")
