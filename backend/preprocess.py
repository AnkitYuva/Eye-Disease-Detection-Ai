import cv2
import numpy as np

def preprocess_image(image_path):
    """
    Reads an image from path, resizes to 224x224, normalizes to [0,1],
    and expands dimensions to match model input shape (1, 224, 224, 3).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Resize to match model input
    img = cv2.resize(img, (224, 224))
    
    # Normalize pixel values to [0, 1]
    img = img / 255.0
    
    # Expand dims to create batch of size 1
    img = np.expand_dims(img, axis=0)
    
    return img
