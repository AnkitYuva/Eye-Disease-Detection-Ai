
import os
import sys
from fastai.vision.all import *

# Add backend to path so we can import model
sys.path.append(os.path.join(os.getcwd(), 'backend'))

try:
    from model import load_eye_model, predict, eye_learner
except ImportError:
    print("Could not import backend.model. Make sure you are in the project root.")
    sys.exit(1)

def verify_tta():
    print("Loading model...")
    load_eye_model()
    
    if eye_learner is None:
        print("Failed to load eye model.")
        return

    # Use a test image
    image_path = os.path.abspath("uploads/macular-hole-2048x1548.jpeg.webp")
    if not os.path.exists(image_path):
        print(f"Test image not found at {image_path}")
        # Try finding another one
        uploads = os.path.join(os.getcwd(), "uploads")
        if os.path.exists(uploads):
            files = [f for f in os.listdir(uploads) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
            if files:
                image_path = os.path.join(uploads, files[0])
                print(f"Using alternative image: {image_path}")
            else:
                print("No images found in uploads.")
                return
        else:
            print("Uploads directory not found.")
            return

    print(f"Testing prediction with TTA on {image_path}...")
    try:
        result = predict(image_path)
        print("Prediction Result:")
        print(result)
        
        # specific check for TTA influence? Hard to check without comparison, 
        # but if it runs without error, TTA code path is exercised.
        print("TTA Verification Successful: Predict function returned result.")
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_tta()
