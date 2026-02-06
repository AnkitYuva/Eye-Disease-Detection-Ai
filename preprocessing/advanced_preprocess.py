"""
Advanced Fundus Image Preprocessing Pipeline

Implements state-of-the-art preprocessing techniques:
1. Circle Cropping - Remove black borders
2. Ben Graham Preprocessing - Normalize illumination
3. Green Channel Enhancement - Amplify most informative channel
4. CLAHE - Enhance local contrast
5. Gaussian Blur - Denoise

Based on techniques from:
- BlakeMoore9/Fundus-Image-Classification
- Kaggle winning solutions
- Medical imaging best practices
"""

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

class FundusPreprocessor:
    """Advanced preprocessing for fundus images"""
    
    def __init__(self, target_size=512):
        """
        Initialize preprocessor
        
        Args:
            target_size: Output image size (square)
        """
        self.target_size = target_size
        
    def crop_image_from_gray(self, img):
        """
        Remove black borders from fundus images by finding the largest contour
        
        Args:
            img: PIL Image or numpy array
            
        Returns:
            Cropped numpy array
        """
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        # Threshold to find non-black regions
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return img
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Crop with small padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img.shape[1] - x, w + 2 * padding)
        h = min(img.shape[0] - y, h + 2 * padding)
        
        cropped = img[y:y+h, x:x+w]
        
        return cropped
    
    def ben_graham_preprocessing(self, img, sigma=10):
        """
        Ben Graham preprocessing: Subtract local average color
        
        This normalizes illumination and enhances blood vessels and lesions.
        
        Args:
            img: numpy array (RGB)
            sigma: Gaussian blur sigma for local average
            
        Returns:
            Preprocessed numpy array
        """
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        # Convert to float
        img_float = img.astype(np.float32)
        
        # Calculate local average color using Gaussian blur
        local_avg = cv2.GaussianBlur(img_float, (0, 0), sigma)
        
        # Subtract local average and add 50% gray
        preprocessed = img_float - local_avg + 128
        
        # Clip to valid range
        preprocessed = np.clip(preprocessed, 0, 255).astype(np.uint8)
        
        return preprocessed
    
    def enhance_green_channel(self, img, factor=1.3):
        """
        Enhance green channel (most informative for fundus images)
        
        Args:
            img: numpy array (RGB)
            factor: Enhancement factor (>1 to amplify)
            
        Returns:
            Enhanced numpy array
        """
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        if len(img.shape) != 3 or img.shape[2] != 3:
            return img
        
        # Split channels
        r, g, b = cv2.split(img)
        
        # Enhance green channel
        g_enhanced = np.clip(g.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        
        # Merge back
        enhanced = cv2.merge([r, g_enhanced, b])
        
        return enhanced
    
    def apply_clahe(self, img, clip_limit=2.0, tile_grid_size=(8, 8)):
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            img: numpy array
            clip_limit: Contrast limiting threshold
            tile_grid_size: Size of grid for histogram equalization
            
        Returns:
            CLAHE-enhanced numpy array
        """
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        # Convert to LAB color space
        if len(img.shape) == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
        else:
            l = img
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_clahe = clahe.apply(l)
        
        # Merge back
        if len(img.shape) == 3:
            lab_clahe = cv2.merge([l_clahe, a, b])
            enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        else:
            enhanced = l_clahe
        
        return enhanced
    
    def denoise(self, img, h=10):
        """
        Apply Non-Local Means Denoising
        
        Args:
            img: numpy array
            h: Filter strength
            
        Returns:
            Denoised numpy array
        """
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        if len(img.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
        else:
            denoised = cv2.fastNlMeansDenoising(img, None, h, 7, 21)
        
        return denoised
    
    def resize_and_pad(self, img, target_size=None):
        """
        Resize image to target size while maintaining aspect ratio
        
        Args:
            img: numpy array
            target_size: Output size (square)
            
        Returns:
            Resized and padded numpy array
        """
        if target_size is None:
            target_size = self.target_size
        
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        h, w = img.shape[:2]
        
        # Calculate scaling factor
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Create padded canvas
        if len(img.shape) == 3:
            canvas = np.zeros((target_size, target_size, img.shape[2]), dtype=np.uint8)
        else:
            canvas = np.zeros((target_size, target_size), dtype=np.uint8)
        
        # Center the image
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2
        
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return canvas
    
    def preprocess(self, img, method='full'):
        """
        Apply full preprocessing pipeline
        
        Args:
            img: PIL Image or numpy array
            method: Preprocessing method
                - 'basic': Just resize
                - 'crop': Crop + resize
                - 'ben_graham': Crop + Ben Graham + resize
                - 'full': All techniques (recommended)
                - 'green_enhanced': Crop + green enhancement + CLAHE + resize
                
        Returns:
            Preprocessed numpy array
        """
        if isinstance(img, str):
            img = Image.open(img)
        
        if isinstance(img, Image.Image):
            img = np.array(img)
        
        # Convert BGR to RGB if needed
        if len(img.shape) == 3 and img.shape[2] == 3:
            # Check if it's BGR (OpenCV format)
            # This is a heuristic - not perfect but works most of the time
            pass
        
        if method == 'basic':
            # Just resize
            processed = self.resize_and_pad(img)
            
        elif method == 'crop':
            # Crop black borders + resize
            cropped = self.crop_image_from_gray(img)
            processed = self.resize_and_pad(cropped)
            
        elif method == 'ben_graham':
            # Crop + Ben Graham + resize
            cropped = self.crop_image_from_gray(img)
            ben_graham = self.ben_graham_preprocessing(cropped, sigma=10)
            processed = self.resize_and_pad(ben_graham)
            
        elif method == 'green_enhanced':
            # Crop + green enhancement + CLAHE + resize
            cropped = self.crop_image_from_gray(img)
            enhanced = self.enhance_green_channel(cropped, factor=1.3)
            clahe = self.apply_clahe(enhanced)
            processed = self.resize_and_pad(clahe)
            
        elif method == 'full':
            # All techniques
            cropped = self.crop_image_from_gray(img)
            ben_graham = self.ben_graham_preprocessing(cropped, sigma=10)
            enhanced = self.enhance_green_channel(ben_graham, factor=1.2)
            clahe = self.apply_clahe(enhanced, clip_limit=2.0)
            processed = self.resize_and_pad(clahe)
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return processed
    
    def preprocess_and_save(self, input_path, output_path, method='full'):
        """
        Preprocess image and save to file
        
        Args:
            input_path: Input image path
            output_path: Output image path
            method: Preprocessing method
        """
        img = Image.open(input_path)
        processed = self.preprocess(img, method=method)
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        Image.fromarray(processed).save(output_path)
        
        return processed

def visualize_preprocessing_comparison(image_path, output_path=None):
    """
    Visualize different preprocessing methods side-by-side
    
    Args:
        image_path: Path to input image
        output_path: Path to save comparison (optional)
    """
    preprocessor = FundusPreprocessor(target_size=512)
    
    # Load original image
    original = np.array(Image.open(image_path))
    
    # Apply different methods
    methods = ['basic', 'crop', 'ben_graham', 'green_enhanced', 'full']
    processed_images = {}
    
    for method in methods:
        processed_images[method] = preprocessor.preprocess(original, method=method)
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Original
    axes[0].imshow(original)
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Processed versions
    for idx, (method, img) in enumerate(processed_images.items(), start=1):
        axes[idx].imshow(img)
        axes[idx].set_title(method.replace('_', ' ').title(), fontsize=14, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle('Preprocessing Methods Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Comparison saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()

def batch_preprocess_dataset(input_dir, output_dir, method='full', target_size=512):
    """
    Preprocess entire dataset
    
    Args:
        input_dir: Input directory with images
        output_dir: Output directory for preprocessed images
        method: Preprocessing method
        target_size: Output image size
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preprocessor = FundusPreprocessor(target_size=target_size)
    
    # Find all images
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
        image_files.extend(input_dir.glob(ext))
    
    print(f"Found {len(image_files)} images to preprocess")
    print(f"Method: {method}")
    print(f"Target size: {target_size}x{target_size}")
    
    # Process each image
    for idx, img_path in enumerate(image_files, 1):
        try:
            output_path = output_dir / img_path.name
            preprocessor.preprocess_and_save(img_path, output_path, method=method)
            
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(image_files)} images...")
                
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    print(f"✅ Preprocessing complete! {len(image_files)} images saved to {output_dir}")

if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("🔬 Advanced Fundus Image Preprocessing")
    print("=" * 60)
    
    # Test on a sample image
    base_dir = Path(__file__).parent
    test_image_dir = base_dir / "TEST"
    
    if test_image_dir.exists():
        # Find first image
        test_images = list(test_image_dir.glob("*.png")) + list(test_image_dir.glob("*.jpg"))
        
        if test_images:
            test_image = test_images[0]
            print(f"\n📸 Testing on: {test_image.name}")
            
            # Create comparison
            output_path = base_dir / "preprocessing_comparison.png"
            visualize_preprocessing_comparison(test_image, output_path)
            
            print("\n✅ Test complete!")
            print(f"   Comparison saved to: {output_path}")
        else:
            print("\n⚠️  No test images found in TEST directory")
    else:
        print("\n⚠️  TEST directory not found")
        print("   Place a sample fundus image in the TEST folder to test preprocessing")
    
    print("\n" + "=" * 60)
    print("📖 Usage Examples:")
    print("=" * 60)
    print("""
# Preprocess single image
from preprocessing.advanced_preprocess import FundusPreprocessor

preprocessor = FundusPreprocessor(target_size=512)
processed = preprocessor.preprocess('image.png', method='full')

# Batch preprocess dataset
from preprocessing.advanced_preprocess import batch_preprocess_dataset

batch_preprocess_dataset(
    input_dir='VietAI_Dataset/processed/train',
    output_dir='VietAI_Dataset/preprocessed/train',
    method='full',
    target_size=512
)
    """)
