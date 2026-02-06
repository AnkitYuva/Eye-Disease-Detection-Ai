"""
VietAI Retinal Disease Dataset Download & Organization Script

This script:
1. Downloads the VietAI dataset from Kaggle
2. Extracts and organizes images
3. Creates train/validation splits
4. Generates dataset statistics
5. Validates image integrity
"""

import os
import zipfile
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import json

# Configuration
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "VietAI_Dataset"
DOWNLOAD_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"

# Disease categories in VietAI dataset
DISEASE_CATEGORIES = [
    'diabetic_retinopathy',
    'opacity', 
    'glaucoma',
    'macular_edema',
    'macular_degeneration',
    'retinal_vascular_occlusion',
    'normal'
]

def check_kaggle_setup():
    """Verify Kaggle API is properly configured"""
    print("=" * 60)
    print("🔍 Checking Kaggle API Setup...")
    print("=" * 60)
    
    try:
        import kaggle
        print("✅ Kaggle package installed")
        
        # Try to authenticate
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print("✅ Kaggle API authenticated successfully")
        return True
        
    except ImportError:
        print("❌ Kaggle package not installed")
        print("   Run: pip install kaggle")
        return False
        
    except Exception as e:
        print(f"❌ Kaggle authentication failed: {e}")
        print("\n📖 Please follow the setup guide in kaggle_setup.md")
        return False

def download_dataset():
    """Download VietAI dataset from Kaggle"""
    print("\n" + "=" * 60)
    print("📥 Downloading VietAI Dataset...")
    print("=" * 60)
    
    # Create download directory
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        import kaggle
        
        # Download competition files
        print("Downloading competition files (this may take several minutes)...")
        kaggle.api.competition_download_files(
            'vietai-advance-retinal-disease-detection-2020',
            path=str(DOWNLOAD_DIR),
            quiet=False
        )
        
        print("✅ Download complete!")
        return True
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        
        if "403" in str(e):
            print("\n⚠️  You need to accept the competition rules first!")
            print("   1. Go to: https://www.kaggle.com/c/vietai-advance-retinal-disease-detection-2020")
            print("   2. Click 'Join Competition' and accept the rules")
            print("   3. Run this script again")
        
        return False

def extract_dataset():
    """Extract downloaded zip files"""
    print("\n" + "=" * 60)
    print("📦 Extracting Dataset...")
    print("=" * 60)
    
    # Find all zip files
    zip_files = list(DOWNLOAD_DIR.glob("*.zip"))
    
    if not zip_files:
        print("❌ No zip files found in download directory")
        return False
    
    for zip_file in zip_files:
        print(f"Extracting {zip_file.name}...")
        
        try:
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(DOWNLOAD_DIR)
            print(f"✅ Extracted {zip_file.name}")
            
        except Exception as e:
            print(f"❌ Failed to extract {zip_file.name}: {e}")
            return False
    
    print("✅ All files extracted successfully!")
    return True

def organize_dataset():
    """Organize images into train/val splits with proper structure"""
    print("\n" + "=" * 60)
    print("📁 Organizing Dataset...")
    print("=" * 60)
    
    # Find the training labels CSV
    csv_files = list(DOWNLOAD_DIR.rglob("*.csv"))
    
    if not csv_files:
        print("❌ No CSV label file found")
        return False
    
    # Use the first CSV found (should be training labels)
    labels_csv = csv_files[0]
    print(f"Found labels: {labels_csv.name}")
    
    # Load labels
    try:
        df = pd.read_csv(labels_csv)
        print(f"✅ Loaded {len(df)} image labels")
        
    except Exception as e:
        print(f"❌ Failed to load labels: {e}")
        return False
    
    # Find image directory
    image_dirs = list(DOWNLOAD_DIR.rglob("Training"))
    if not image_dirs:
        image_dirs = list(DOWNLOAD_DIR.rglob("train"))
    
    if not image_dirs:
        print("❌ Could not find image directory")
        return False
    
    image_dir = image_dirs[0]
    print(f"Found images in: {image_dir}")
    
    # Create processed directories
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Split dataset (80% train, 20% validation)
    from sklearn.model_selection import train_test_split
    
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"\n📊 Dataset Split:")
    print(f"   Training: {len(train_df)} images")
    print(f"   Validation: {len(val_df)} images")
    
    # Copy images to organized structure
    def copy_images(df_subset, target_dir, split_name):
        print(f"\nCopying {split_name} images...")
        copied = 0
        failed = 0
        
        for idx, row in df_subset.iterrows():
            # Find image file
            img_id = row['ID'] if 'ID' in row else row.iloc[0]
            
            # Try different extensions
            for ext in ['.png', '.jpg', '.jpeg']:
                src_path = image_dir / f"{img_id}{ext}"
                if src_path.exists():
                    dst_path = target_dir / f"{img_id}{ext}"
                    
                    try:
                        shutil.copy2(src_path, dst_path)
                        copied += 1
                        
                        if copied % 100 == 0:
                            print(f"   Copied {copied} images...")
                        
                        break
                        
                    except Exception as e:
                        failed += 1
                        print(f"   ⚠️  Failed to copy {img_id}: {e}")
        
        print(f"✅ {split_name}: Copied {copied} images, {failed} failed")
        return copied, failed
    
    train_copied, train_failed = copy_images(train_df, TRAIN_DIR, "Training")
    val_copied, val_failed = copy_images(val_df, VAL_DIR, "Validation")
    
    # Save label CSVs
    train_labels_path = PROCESSED_DIR / "train_labels.csv"
    val_labels_path = PROCESSED_DIR / "val_labels.csv"
    
    train_df.to_csv(train_labels_path, index=False)
    val_df.to_csv(val_labels_path, index=False)
    
    print(f"\n✅ Labels saved:")
    print(f"   {train_labels_path}")
    print(f"   {val_labels_path}")
    
    return True

def validate_images():
    """Validate image integrity"""
    print("\n" + "=" * 60)
    print("🔍 Validating Images...")
    print("=" * 60)
    
    corrupted = []
    
    for split_dir in [TRAIN_DIR, VAL_DIR]:
        if not split_dir.exists():
            continue
        
        split_name = split_dir.name
        images = list(split_dir.glob("*.*"))
        
        print(f"\nChecking {split_name} images ({len(images)} files)...")
        
        for img_path in images:
            try:
                img = Image.open(img_path)
                img.verify()  # Verify it's a valid image
                
            except Exception as e:
                corrupted.append((img_path, str(e)))
                print(f"   ⚠️  Corrupted: {img_path.name}")
    
    if corrupted:
        print(f"\n⚠️  Found {len(corrupted)} corrupted images")
        
        # Save corrupted list
        corrupted_log = PROCESSED_DIR / "corrupted_images.txt"
        with open(corrupted_log, 'w') as f:
            for path, error in corrupted:
                f.write(f"{path}: {error}\n")
        
        print(f"   List saved to: {corrupted_log}")
    else:
        print("\n✅ All images are valid!")
    
    return len(corrupted) == 0

def generate_statistics():
    """Generate dataset statistics"""
    print("\n" + "=" * 60)
    print("📊 Generating Dataset Statistics...")
    print("=" * 60)
    
    stats = {
        'total_images': 0,
        'train_images': 0,
        'val_images': 0,
        'disease_distribution': {},
        'image_sizes': [],
        'multi_label_count': 0
    }
    
    # Load labels
    train_labels = pd.read_csv(PROCESSED_DIR / "train_labels.csv")
    val_labels = pd.read_csv(PROCESSED_DIR / "val_labels.csv")
    
    stats['train_images'] = len(train_labels)
    stats['val_images'] = len(val_labels)
    stats['total_images'] = stats['train_images'] + stats['val_images']
    
    # Analyze disease distribution (assuming multi-label columns)
    disease_cols = [col for col in train_labels.columns if col != 'ID']
    
    for col in disease_cols:
        if col in train_labels.columns:
            count = train_labels[col].sum() if train_labels[col].dtype in [int, float] else 0
            stats['disease_distribution'][col] = int(count)
    
    # Count multi-label cases
    if len(disease_cols) > 0:
        # Sum across disease columns for each row
        label_sums = train_labels[disease_cols].sum(axis=1)
        stats['multi_label_count'] = int((label_sums > 1).sum())
    
    # Sample image sizes
    sample_images = list(TRAIN_DIR.glob("*.*"))[:100]
    for img_path in sample_images:
        try:
            img = Image.open(img_path)
            stats['image_sizes'].append(img.size)
        except:
            pass
    
    # Calculate average size
    if stats['image_sizes']:
        avg_width = np.mean([s[0] for s in stats['image_sizes']])
        avg_height = np.mean([s[1] for s in stats['image_sizes']])
        stats['avg_image_size'] = (int(avg_width), int(avg_height))
    
    # Save statistics
    stats_file = PROCESSED_DIR / "dataset_statistics.json"
    
    # Convert for JSON serialization
    stats_json = stats.copy()
    stats_json['image_sizes'] = [list(s) for s in stats['image_sizes'][:10]]  # Save only first 10
    
    with open(stats_file, 'w') as f:
        json.dump(stats_json, f, indent=2)
    
    # Print summary
    print(f"\n📈 Dataset Summary:")
    print(f"   Total Images: {stats['total_images']}")
    print(f"   Training: {stats['train_images']}")
    print(f"   Validation: {stats['val_images']}")
    print(f"   Multi-label cases: {stats['multi_label_count']}")
    
    if 'avg_image_size' in stats:
        print(f"   Average size: {stats['avg_image_size']}")
    
    print(f"\n   Disease Distribution:")
    for disease, count in stats['disease_distribution'].items():
        print(f"      {disease}: {count}")
    
    print(f"\n✅ Statistics saved to: {stats_file}")
    
    return stats

def main():
    """Main execution flow"""
    print("\n" + "=" * 60)
    print("🚀 VietAI Dataset Download & Setup")
    print("=" * 60)
    
    # Step 1: Check Kaggle setup
    if not check_kaggle_setup():
        print("\n❌ Setup incomplete. Please configure Kaggle API first.")
        print("📖 See: kaggle_setup.md")
        return
    
    # Step 2: Download dataset
    if not DOWNLOAD_DIR.exists() or not list(DOWNLOAD_DIR.glob("*.zip")):
        if not download_dataset():
            return
    else:
        print("\n✅ Dataset already downloaded, skipping download...")
    
    # Step 3: Extract dataset
    if not extract_dataset():
        return
    
    # Step 4: Organize dataset
    if not organize_dataset():
        return
    
    # Step 5: Validate images
    validate_images()
    
    # Step 6: Generate statistics
    generate_statistics()
    
    print("\n" + "=" * 60)
    print("✅ DATASET SETUP COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Dataset location: {PROCESSED_DIR}")
    print(f"   Training images: {TRAIN_DIR}")
    print(f"   Validation images: {VAL_DIR}")
    print(f"   Labels: {PROCESSED_DIR / 'train_labels.csv'}")
    print("\n🎯 Next step: Run dataset_explorer.py to visualize the data")
    print("=" * 60)

if __name__ == "__main__":
    # Install required packages if missing
    try:
        import sklearn
    except ImportError:
        print("Installing scikit-learn...")
        os.system("pip install scikit-learn")
    
    main()
