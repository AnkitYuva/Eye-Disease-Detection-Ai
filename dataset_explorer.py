"""
Dataset Explorer for VietAI Retinal Disease Dataset

Interactive tool to:
- Visualize disease distributions
- Show sample images per category
- Display multi-label statistics
- Generate exploratory data analysis reports
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
import json

# Configuration
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "VietAI_Dataset" / "processed"
TRAIN_LABELS = DATASET_DIR / "train_labels.csv"
VAL_LABELS = DATASET_DIR / "val_labels.csv"
TRAIN_IMAGES = DATASET_DIR / "train"
VAL_IMAGES = DATASET_DIR / "val"

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

def load_dataset():
    """Load training and validation labels"""
    print("=" * 60)
    print("📊 Loading Dataset...")
    print("=" * 60)
    
    if not TRAIN_LABELS.exists():
        print("❌ Dataset not found. Please run download_vietai_dataset.py first")
        return None, None
    
    train_df = pd.read_csv(TRAIN_LABELS)
    val_df = pd.read_csv(VAL_LABELS)
    
    print(f"✅ Training samples: {len(train_df)}")
    print(f"✅ Validation samples: {len(val_df)}")
    
    return train_df, val_df

def analyze_disease_distribution(df, split_name="Training"):
    """Analyze and visualize disease distribution"""
    print(f"\n📈 Analyzing {split_name} Disease Distribution...")
    
    # Get disease columns (exclude ID)
    disease_cols = [col for col in df.columns if col not in ['ID', 'image_id']]
    
    if not disease_cols:
        print("⚠️  No disease columns found in dataset")
        return
    
    # Count positive cases for each disease
    disease_counts = {}
    for col in disease_cols:
        if df[col].dtype in [int, float, bool]:
            disease_counts[col] = int(df[col].sum())
    
    # Sort by count
    disease_counts = dict(sorted(disease_counts.items(), key=lambda x: x[1], reverse=True))
    
    print(f"\n🔍 Disease Distribution ({split_name}):")
    for disease, count in disease_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   {disease:30s}: {count:5d} ({percentage:5.2f}%)")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(12, 6))
    diseases = list(disease_counts.keys())
    counts = list(disease_counts.values())
    
    bars = ax.bar(diseases, counts, color='steelblue', alpha=0.8)
    ax.set_xlabel('Disease', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Cases', fontsize=12, fontweight='bold')
    ax.set_title(f'{split_name} Dataset - Disease Distribution', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(DATASET_DIR / f'{split_name.lower()}_disease_distribution.png', dpi=150)
    print(f"✅ Saved visualization: {split_name.lower()}_disease_distribution.png")
    plt.close()
    
    return disease_counts

def analyze_multi_label(df, split_name="Training"):
    """Analyze multi-label statistics"""
    print(f"\n🏷️  Analyzing Multi-Label Statistics ({split_name})...")
    
    disease_cols = [col for col in df.columns if col not in ['ID', 'image_id']]
    
    if not disease_cols:
        return
    
    # Count diseases per image
    df_diseases = df[disease_cols]
    diseases_per_image = df_diseases.sum(axis=1)
    
    # Statistics
    label_counts = diseases_per_image.value_counts().sort_index()
    
    print(f"\n📊 Labels per Image:")
    for num_labels, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   {int(num_labels)} disease(s): {count:5d} images ({percentage:5.2f}%)")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(label_counts.index, label_counts.values, color='coral', alpha=0.8)
    ax.set_xlabel('Number of Diseases per Image', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax.set_title(f'{split_name} Dataset - Multi-Label Distribution', fontsize=14, fontweight='bold')
    ax.set_xticks(range(int(diseases_per_image.max()) + 1))
    
    plt.tight_layout()
    plt.savefig(DATASET_DIR / f'{split_name.lower()}_multilabel_distribution.png', dpi=150)
    print(f"✅ Saved visualization: {split_name.lower()}_multilabel_distribution.png")
    plt.close()
    
    return label_counts

def show_sample_images(df, image_dir, disease_col=None, n_samples=6):
    """Display sample images for a specific disease or random samples"""
    print(f"\n🖼️  Displaying Sample Images...")
    
    if disease_col:
        # Filter for specific disease
        disease_samples = df[df[disease_col] == 1]
        if len(disease_samples) == 0:
            print(f"⚠️  No samples found for {disease_col}")
            return
        samples = disease_samples.sample(min(n_samples, len(disease_samples)))
        title = f"Sample Images - {disease_col}"
    else:
        # Random samples
        samples = df.sample(min(n_samples, len(df)))
        title = "Random Sample Images"
    
    # Create subplot grid
    cols = 3
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if n_samples > 1 else [axes]
    
    for idx, (_, row) in enumerate(samples.iterrows()):
        if idx >= n_samples:
            break
        
        # Find image file
        img_id = row['ID'] if 'ID' in row else row.iloc[0]
        
        img_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential_path = image_dir / f"{img_id}{ext}"
            if potential_path.exists():
                img_path = potential_path
                break
        
        if img_path and img_path.exists():
            try:
                img = Image.open(img_path)
                axes[idx].imshow(img)
                axes[idx].axis('off')
                
                # Add disease labels
                disease_cols = [col for col in df.columns if col not in ['ID', 'image_id']]
                diseases = [col for col in disease_cols if row[col] == 1]
                label = ', '.join(diseases) if diseases else 'Normal'
                axes[idx].set_title(label, fontsize=10, fontweight='bold')
                
            except Exception as e:
                axes[idx].text(0.5, 0.5, f"Error loading\n{img_id}", 
                              ha='center', va='center')
                axes[idx].axis('off')
        else:
            axes[idx].text(0.5, 0.5, f"Image not found\n{img_id}", 
                          ha='center', va='center')
            axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(len(samples), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filename = f"sample_images_{disease_col if disease_col else 'random'}.png"
    plt.savefig(DATASET_DIR / filename, dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()

def analyze_image_properties(image_dir, n_samples=100):
    """Analyze image properties (size, aspect ratio, etc.)"""
    print(f"\n📐 Analyzing Image Properties...")
    
    image_files = list(image_dir.glob("*.*"))[:n_samples]
    
    if not image_files:
        print("⚠️  No images found")
        return
    
    widths = []
    heights = []
    aspect_ratios = []
    file_sizes = []
    
    for img_path in image_files:
        try:
            img = Image.open(img_path)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            aspect_ratios.append(w / h)
            file_sizes.append(img_path.stat().st_size / 1024)  # KB
            
        except Exception as e:
            continue
    
    print(f"\n📊 Image Statistics (from {len(widths)} samples):")
    print(f"   Width:  {np.mean(widths):.0f} ± {np.std(widths):.0f} px (min: {np.min(widths)}, max: {np.max(widths)})")
    print(f"   Height: {np.mean(heights):.0f} ± {np.std(heights):.0f} px (min: {np.min(heights)}, max: {np.max(heights)})")
    print(f"   Aspect Ratio: {np.mean(aspect_ratios):.2f} ± {np.std(aspect_ratios):.2f}")
    print(f"   File Size: {np.mean(file_sizes):.1f} ± {np.std(file_sizes):.1f} KB")
    
    # Visualize distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].hist(widths, bins=30, color='skyblue', alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Image Width Distribution')
    
    axes[0, 1].hist(heights, bins=30, color='lightcoral', alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Height (pixels)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Image Height Distribution')
    
    axes[1, 0].hist(aspect_ratios, bins=30, color='lightgreen', alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Aspect Ratio (W/H)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Aspect Ratio Distribution')
    
    axes[1, 1].hist(file_sizes, bins=30, color='plum', alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('File Size (KB)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('File Size Distribution')
    
    plt.tight_layout()
    plt.savefig(DATASET_DIR / 'image_properties.png', dpi=150)
    print(f"✅ Saved visualization: image_properties.png")
    plt.close()

def generate_eda_report(train_df, val_df):
    """Generate comprehensive EDA report"""
    print("\n" + "=" * 60)
    print("📝 Generating EDA Report...")
    print("=" * 60)
    
    report = []
    report.append("# VietAI Retinal Disease Dataset - Exploratory Data Analysis\n")
    report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    report.append("## Dataset Overview\n")
    report.append(f"- **Total Images**: {len(train_df) + len(val_df)}\n")
    report.append(f"- **Training Set**: {len(train_df)} images\n")
    report.append(f"- **Validation Set**: {len(val_df)} images\n")
    report.append(f"- **Split Ratio**: {len(train_df)/(len(train_df)+len(val_df))*100:.1f}% / {len(val_df)/(len(train_df)+len(val_df))*100:.1f}%\n\n")
    
    disease_cols = [col for col in train_df.columns if col not in ['ID', 'image_id']]
    report.append(f"## Disease Categories ({len(disease_cols)})\n")
    for col in disease_cols:
        report.append(f"- {col}\n")
    report.append("\n")
    
    report.append("## Visualizations\n")
    report.append("- ![Training Distribution](training_disease_distribution.png)\n")
    report.append("- ![Validation Distribution](validation_disease_distribution.png)\n")
    report.append("- ![Multi-Label Distribution](training_multilabel_distribution.png)\n")
    report.append("- ![Image Properties](image_properties.png)\n\n")
    
    report.append("## Key Findings\n")
    
    # Class imbalance
    disease_counts = {col: int(train_df[col].sum()) for col in disease_cols if col in train_df.columns}
    max_disease = max(disease_counts, key=disease_counts.get)
    min_disease = min(disease_counts, key=disease_counts.get)
    imbalance_ratio = disease_counts[max_disease] / max(disease_counts[min_disease], 1)
    
    report.append(f"- **Class Imbalance**: {imbalance_ratio:.1f}x (most common: {max_disease}, least common: {min_disease})\n")
    
    # Multi-label
    df_diseases = train_df[disease_cols]
    diseases_per_image = df_diseases.sum(axis=1)
    multi_label_pct = (diseases_per_image > 1).sum() / len(train_df) * 100
    
    report.append(f"- **Multi-Label Cases**: {multi_label_pct:.1f}% of images have multiple diseases\n")
    report.append(f"- **Average Diseases per Image**: {diseases_per_image.mean():.2f}\n\n")
    
    report.append("## Recommendations\n")
    report.append("- Use **multi-label classification** approach (BCEWithLogitsLoss)\n")
    report.append("- Apply **class weighting** or **focal loss** to handle imbalance\n")
    report.append("- Use **data augmentation** to increase minority class samples\n")
    report.append("- Consider **stratified sampling** to maintain class distribution\n\n")
    
    # Save report
    report_path = DATASET_DIR / "EDA_REPORT.md"
    with open(report_path, 'w') as f:
        f.writelines(report)
    
    print(f"✅ Report saved: {report_path}")

def main():
    """Main execution"""
    print("\n" + "=" * 60)
    print("🔍 VietAI Dataset Explorer")
    print("=" * 60)
    
    # Load dataset
    train_df, val_df = load_dataset()
    
    if train_df is None:
        return
    
    # Analyze disease distribution
    analyze_disease_distribution(train_df, "Training")
    analyze_disease_distribution(val_df, "Validation")
    
    # Analyze multi-label statistics
    analyze_multi_label(train_df, "Training")
    analyze_multi_label(val_df, "Validation")
    
    # Show sample images
    disease_cols = [col for col in train_df.columns if col not in ['ID', 'image_id']]
    
    # Random samples
    show_sample_images(train_df, TRAIN_IMAGES, disease_col=None, n_samples=6)
    
    # Samples per disease (first 3 diseases)
    for disease in disease_cols[:3]:
        show_sample_images(train_df, TRAIN_IMAGES, disease_col=disease, n_samples=6)
    
    # Analyze image properties
    analyze_image_properties(TRAIN_IMAGES, n_samples=200)
    
    # Generate comprehensive report
    generate_eda_report(train_df, val_df)
    
    print("\n" + "=" * 60)
    print("✅ EXPLORATION COMPLETE!")
    print("=" * 60)
    print(f"\n📁 All visualizations saved to: {DATASET_DIR}")
    print(f"📄 Full report: {DATASET_DIR / 'EDA_REPORT.md'}")
    print("\n🎯 Next step: Implement preprocessing pipeline")
    print("=" * 60)

if __name__ == "__main__":
    # Install required packages if missing
    try:
        import matplotlib
        import seaborn
    except ImportError:
        print("Installing visualization packages...")
        import os
        os.system("pip install matplotlib seaborn")
    
    main()
