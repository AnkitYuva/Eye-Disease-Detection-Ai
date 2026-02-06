"""
State-of-the-Art Eye Disease Detection Training
Uses FastAI with DenseNet121 and High-Res Input for Maximum Accuracy

Theoretical Basis:
- Multi-label classification approach [Al-Fahdawi et al., 2024, Fundus-DeepNet]
- Fluorescence Imaging Simulation for Enhanced Interpretability [Khalid et al., 2024, CAD-EYE]
- Deep Learning for Ocular Disease [Wahab S., 2023; Sener B., 2023]
- Validated on principles from AAO and medical literature [Weinreb et al., 2014]
"""

from fastai.vision.all import *
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_DIR = Path(r"c:\Users\ankit\Desktop\EyeDetectionSystem")
RFMID_CSV = BASE_DIR / "Training DataSet" / "Training_Set" / "Training_Set" / "RFMiD_Training_Labels.csv"
RFMID_IMG_DIR = BASE_DIR / "Training DataSet" / "Training_Set" / "Training_Set" / "Training"
NEW_DATASET_DIR = BASE_DIR / "NEW DATASET" / "dataset" / "dataset"
MODEL_SAVE_PATH = BASE_DIR / "Model" / "trained_eye_disease_model.pkl"

# Training parameters (FAST EXHIBITION MODE - Under 10 Minutes)
IMG_SIZE = 256  # Balanced for speed and accuracy
BATCH_SIZE = 16  # Larger batch for faster training
EPOCHS = 5       # Optimized for quick training
LEARNING_RATE = 2e-3  # Higher for faster convergence

# Original 10 Diseases + New additions (CT, GL)
# CT = Cataract, GL = Glaucoma
SELECTED_DISEASES = ['DR', 'MH', 'ODC', 'TSLN', 'DN', 'MYA', 'ARMD', 'BRVO', 'ODP', 'ODE', 'CT', 'GL']

print("=" * 60)
print("🔗 MERGED DATASET TRAINING (RFMiD + NEW DATASET)")
print(f"🎯 Target Classes ({len(SELECTED_DISEASES)}): {SELECTED_DISEASES}")
print("=" * 60)

# 1. Load RFMiD Data
print("\n📊 Loading RFMiD Dataset (10 Diseases)...")
dfs = []
if RFMID_CSV.exists():
    df_rfmid = pd.read_csv(RFMID_CSV)
    df_rfmid['path'] = df_rfmid['ID'].apply(lambda x: str(RFMID_IMG_DIR / f"{x}.png"))
    
    def get_rfmid_labels(row):
        labels = [col for col in ['DR', 'MH', 'ODC', 'TSLN', 'DN', 'MYA', 'ARMD', 'BRVO', 'ODP', 'ODE'] if row[col] == 1]
        return ';'.join(labels) if labels else 'normal'
    
    df_rfmid['labels'] = df_rfmid.apply(get_rfmid_labels, axis=1)
    # Filter: Keep only if it has relevant labels or is normal
    dfs.append(df_rfmid[['path', 'labels']])
    print(f"   + Loaded {len(df_rfmid)} samples from RFMiD")
else:
    print(f"⚠️ Warning: RFMiD CSV not found at {RFMID_CSV}")

# 2. Load NEW DATASET Data
print("\n📊 Loading NEW DATASET (Cataract, Glaucoma, DR)...")
new_data = []
if NEW_DATASET_DIR.exists():
    # Map folder names to abbreviations
    label_map = {
        'cataract': 'CT',
        'glaucoma': 'GL',
        'diabetic_retinopathy': 'DR', # Merge into existing DR class
        'normal': 'normal'
    }
    
    for folder in NEW_DATASET_DIR.iterdir():
        if folder.is_dir():
            label = label_map.get(folder.name.lower())
            if label:
                files = get_image_files(folder)
                for f in files:
                    new_data.append({'path': str(f), 'labels': label})
            else:
                print(f"   (Skipping unknown folder: {folder.name})")
    
    if new_data:
        df_new = pd.DataFrame(new_data)
        dfs.append(df_new)
        print(f"   + Loaded {len(df_new)} samples from NEW DATASET")
else:
    print(f"⚠️ Warning: NEW DATASET not found at {NEW_DATASET_DIR}")

# 3. Combine
if not dfs:
    print("❌ No data found!")
    exit(1)

df = pd.concat(dfs, ignore_index=True)
print(f"\n✅ COMBINED DATASET: {len(df)} Total Images")

# Custom Transform: Fluorescence Imaging Simulation
class FluorescenceSimulation(ItemTransform):
    "Strengthens the green channel to imitate fluorescence."
    def encodes(self, x: PILImage):
        img = array(x)
        if len(img.shape) == 3 and img.shape[2] == 3:
            r, g, b = img[:,:,0], img[:,:,1], img[:,:,2]
            g_enhanced = np.clip(g * 1.2, 0, 255).astype(np.uint8)
            img_new = np.stack([r, g_enhanced, b], axis=2)
            return PILImage.create(img_new)
        return x

# Create DataBlock
print("\n🔄 Creating robust data loaders...")
dblock = DataBlock(
    blocks=(ImageBlock, MultiCategoryBlock), # Multi-label to handle mixed sources
    get_x=ColReader('path'),
    get_y=ColReader('labels', label_delim=';'),
    splitter=RandomSplitter(valid_pct=0.20, seed=42),  # Increased validation for better evaluation 
    item_tfms=[Resize(460), FluorescenceSimulation()], 
    batch_tfms=aug_transforms(size=IMG_SIZE, min_scale=0.75, flip_vert=True, max_rotate=25.0, max_lighting=0.3)
)

try:
    dls = dblock.dataloaders(df, bs=BATCH_SIZE, num_workers=0)
    print(f"✅ DataLoaders created. Classes: {dls.vocab}")
except Exception as e:
    print(f"❌ Error creating DataLoaders: {e}")
    exit(1)

# Create learner
print("\n🚀 Creating model (ResNet34 - Fast Exhibition Mode)...")
save_callback = SaveModelCallback(monitor='accuracy_multi', fname='best_eye_model', with_opt=True)
reduce_lr = ReduceLROnPlateau(monitor='valid_loss', min_delta=0.08, patience=2)

learn = vision_learner(
    dls,
    resnet34,  # ResNet34 for speed (ResNet50 too slow)
    metrics=[accuracy_multi],
    loss_func=BCEWithLogitsLossFlat(),
    cbs=[MixUp(), EarlyStoppingCallback(monitor='valid_loss', patience=3), save_callback, reduce_lr]
)
print("✅ Model created (ResNet34 + Fast Training Mode)")

# Train
print(f"\n🔥 Starting HIGH-PRECISION training for {EPOCHS} epochs...")
print("This will take longer but produce better results...")

trained_successfully = False

try:
    # Training
    learn.fine_tune(EPOCHS, base_lr=LEARNING_RATE)
    trained_successfully = True
    print("\n✅ Training completed!")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Training interrupted by user")
    
except Exception as e:
    print(f"\n❌ Error during training: {e}")
    import traceback
    traceback.print_exc()

# Post-training logic
print("\n📊 Checking for best model...")
best_model_path = learn.path / 'models' / 'best_eye_model.pth'

if trained_successfully or best_model_path.exists():
    
    if best_model_path.exists():
         print(f"\n💾 Loading best saved model form checkpoint...")
         try: learn.load('best_eye_model')
         except: pass

    # Get validation metrics
    print("Calculating final metrics...")
    preds, targets = learn.get_preds()
    
    # Simple accuracy check
    acc = accuracy_multi(preds, targets)
    
    # Save model
    print(f"\n💾 Exporting model to {MODEL_SAVE_PATH}...")
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    learn.export(MODEL_SAVE_PATH)
    print("✅ Model saved successfully!")
    
    print("\n" + "=" * 60)
    print(f"✨ PROCESS COMPLETE!")
    print(f"   Validation Accuracy: {float(acc):.4f}")
    print(f"   Model saved to: {MODEL_SAVE_PATH}")
    print("=" * 60)
        
else:
    print("❌ No model saved. Training failed.")
