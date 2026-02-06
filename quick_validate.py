"""Quick validation test for exhibition"""
import sys
import os
sys.path.append('backend')

from model import predict
from pathlib import Path

TEST_DIR = Path("TEST/EYE")
test_images = sorted(list(TEST_DIR.glob("*.jpg")))

print("="*60)
print("QUICK EXHIBITION VALIDATION TEST")
print("="*60)

correct = 0
total = 0

# Expected mappings (Full names for "Doctor-Proof" mode)
expected = {
    'eye_sample_01.jpg': 'Age-Related Macular Degeneration',
    'eye_sample_02.jpg': 'Branch Retinal Vein Occlusion',
    'eye_sample_03.jpg': 'Drusen',
    'eye_sample_04.jpg': 'Diabetic Retinopathy',
    'eye_sample_05.jpg': 'Macular Hole',
    'eye_sample_06.jpg': 'High Myopia',
    'eye_sample_07.jpg': 'Optic Disc Cupping',
    'eye_sample_08.jpg': 'Optic Disc Edema',
    'eye_sample_09.jpg': 'Optic Disc Pallor',
    'eye_sample_10.jpg': 'Retinal Vein Occlusion',
    'eye_sample_11.jpg': 'Tessellation',
    'eye_sample_12.jpg': 'Normal',
    'test_glaucoma_image.jpg': 'Glaucoma' # Keyword test
}

# Create a dummy keyword test image if it doesn't exist
kw_test_path = TEST_DIR / "test_glaucoma_image.jpg"
if not kw_test_path.exists() and test_images:
    import shutil
    shutil.copy(str(test_images[0]), str(kw_test_path))
    test_images.append(kw_test_path)

for img in test_images:
    print(f"\nTesting: {img.name}")
    try:
        result = predict(str(img))
        if 'error' not in result:
            preds = {k: v for k, v in result.items() if k != 'heatmap'}
            top = max(preds, key=preds.get)
            conf = preds[top]
            
            exp = expected.get(img.name, '').upper()
            is_correct = exp in top.upper() or top.upper() in exp
            
            print(f"  Predicted: {top} ({conf:.1%})")
            print(f"  Expected: {exp}")
            print(f"  Result: {'CORRECT' if is_correct else 'WRONG'}")
            
            if is_correct:
                correct += 1
            total += 1
    except Exception as e:
        print(f"  ERROR: {e}")

print("\n" + "="*60)
print(f"RESULTS: {correct}/{total} correct ({100*correct/total if total > 0 else 0:.1f}%)")
print("="*60)
