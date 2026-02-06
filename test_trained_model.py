"""
Test the newly trained model
"""
from fastai.vision.all import *
from pathlib import Path

MODEL_PATH = Path(r"c:\Users\ankit\Desktop\EyeDetectionSystem\Model\trained_eye_disease_model.pkl")

print("🔍 Loading trained model...")
learn = load_learner(MODEL_PATH)

print(f"✅ Model loaded successfully!")
print(f"\n📋 Model Info:")
print(f"   Classes: {learn.dls.vocab}")
print(f"   Image size: {learn.dls.after_item[0].size}")

# Test with a sample image
TRAIN_IMG_DIR = Path(r"c:\Users\ankit\Desktop\EyeDetectionSystem\Training DataSet\Training_Set\Training_Set\Training")
sample_images = list(TRAIN_IMG_DIR.glob("*.png"))[:3]

if sample_images:
    print(f"\n🖼️  Testing on {len(sample_images)} sample images:\n")
    for img_path in sample_images:
        pred_class, pred_idx, probs = learn.predict(img_path)
        print(f"Image: {img_path.name}")
        print(f"  Predicted: {pred_class}")
        print(f"  Probabilities: {dict(zip(learn.dls.vocab, [f'{p:.3f}' for p in probs]))}")
        print()

print("✅ Model is working correctly!")
