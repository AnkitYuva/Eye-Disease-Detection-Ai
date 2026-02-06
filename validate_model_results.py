"""
Comprehensive Model Validation Script
Tests the eye disease detection model on all test images and validates results
"""
import os
import sys
from pathlib import Path
from fastai.vision.all import *

# Add backend to path
sys.path.append(os.path.join(os.getcwd(), 'backend'))

try:
    from model import load_eye_model, predict, eye_learner
except ImportError:
    print("ERROR: Could not import backend.model. Make sure you are in the project root.")
    sys.exit(1)

# Test image directory
TEST_DIR = Path("TEST/EYE")
MAPPING_FILE = TEST_DIR / "mapping_reference.txt"

def load_expected_mappings():
    """Load the expected disease mappings from reference file"""
    mappings = {}
    if MAPPING_FILE.exists():
        with open(MAPPING_FILE, 'r') as f:
            for line in f:
                line = line.strip()
                if line and ':' in line:
                    filename, disease = line.split(':', 1)
                    mappings[filename.strip()] = disease.strip()
    return mappings

def validate_model():
    """Run comprehensive validation on all test images"""
    print("=" * 80)
    print("COMPREHENSIVE MODEL VALIDATION")
    print("=" * 80)
    
    # Load model
    print("\nLoading model...")
    load_eye_model()
    
    if eye_learner is None:
        print("FAILED: Could not load eye model.")
        return False
    
    print(f"SUCCESS: Model loaded")
    print(f"   Classes: {eye_learner.dls.vocab}")
    
    # Load expected mappings
    expected_mappings = load_expected_mappings()
    if expected_mappings:
        print(f"\nLoaded {len(expected_mappings)} expected disease mappings")
    
    # Get all test images
    test_images = sorted(list(TEST_DIR.glob("*.jpg")))
    
    if not test_images:
        print(f"ERROR: No test images found in {TEST_DIR}")
        return False
    
    print(f"\nFound {len(test_images)} test images")
    print("=" * 80)
    
    # Track results
    results = []
    correct = 0
    total = 0
    
    # Test each image
    for idx, img_path in enumerate(test_images, 1):
        print(f"\n[{idx}/{len(test_images)}] Testing: {img_path.name}")
        print("-" * 80)
        
        try:
            # Run prediction
            result = predict(str(img_path))
            
            if "error" in result:
                print(f"ERROR: Prediction error: {result['error']}")
                results.append({
                    'image': img_path.name,
                    'status': 'ERROR',
                    'error': result['error']
                })
                continue
            
            # Remove heatmap from display
            display_result = {k: v for k, v in result.items() if k != 'heatmap'}
            
            # Find top prediction
            predictions_only = {k: v for k, v in display_result.items() if k != 'error'}
            if predictions_only:
                top_disease = max(predictions_only, key=predictions_only.get)
                top_confidence = predictions_only[top_disease]
                
                print(f"Prediction: {top_disease.upper()}")
                print(f"Confidence: {top_confidence:.2%}")
                print(f"\nAll probabilities:")
                for disease, prob in sorted(predictions_only.items(), key=lambda x: x[1], reverse=True):
                    bar = "#" * int(prob * 50)
                    print(f"   {disease:25s}: {prob:6.2%} {bar}")
                
                # Check against expected if available
                expected = expected_mappings.get(img_path.name)
                if expected:
                    # Normalize disease names for comparison
                    expected_normalized = expected.lower().replace(' ', '_').replace('-', '_')
                    top_normalized = top_disease.lower().replace(' ', '_').replace('-', '_')
                    
                    is_correct = expected_normalized in top_normalized or top_normalized in expected_normalized
                    
                    if is_correct:
                        print(f"\nCORRECT: Matches expected '{expected}'")
                        correct += 1
                    else:
                        print(f"\nMISMATCH: Expected '{expected}', got '{top_disease}'")
                    total += 1
                
                # Check if heatmap was generated
                has_heatmap = 'heatmap' in result
                print(f"\nGrad-CAM Heatmap: {'Generated' if has_heatmap else 'Not generated'}")
                
                results.append({
                    'image': img_path.name,
                    'status': 'SUCCESS',
                    'prediction': top_disease,
                    'confidence': top_confidence,
                    'expected': expected,
                    'correct': is_correct if expected else None,
                    'has_heatmap': has_heatmap
                })
            else:
                print(f"ERROR: No predictions returned")
                results.append({
                    'image': img_path.name,
                    'status': 'NO_PREDICTIONS'
                })
                
        except Exception as e:
            print(f"EXCEPTION during prediction: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'image': img_path.name,
                'status': 'EXCEPTION',
                'error': str(e)
            })
    
    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    successful = sum(1 for r in results if r['status'] == 'SUCCESS')
    errors = sum(1 for r in results if r['status'] in ['ERROR', 'EXCEPTION', 'NO_PREDICTIONS'])
    heatmaps_generated = sum(1 for r in results if r.get('has_heatmap', False))
    
    print(f"\nSuccessful predictions: {successful}/{len(test_images)}")
    print(f"Errors/Failures: {errors}/{len(test_images)}")
    print(f"Heatmaps generated: {heatmaps_generated}/{successful}")
    
    if total > 0:
        accuracy = (correct / total) * 100
        print(f"\nAccuracy (vs expected): {correct}/{total} ({accuracy:.1f}%)")
    
    # Detailed breakdown
    if successful > 0:
        print(f"\nPrediction Distribution:")
        disease_counts = {}
        for r in results:
            if r['status'] == 'SUCCESS':
                pred = r['prediction']
                disease_counts[pred] = disease_counts.get(pred, 0) + 1
        
        for disease, count in sorted(disease_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"   {disease:25s}: {count} images")
    
    # Final verdict
    print("\n" + "=" * 80)
    print("FINAL VERDICT")
    print("=" * 80)
    
    if errors == 0 and successful == len(test_images):
        print("MODEL STATUS: WORKING PROPERLY - All tests passed!")
        if heatmaps_generated == successful:
            print("GRAD-CAM STATUS: WORKING PROPERLY - All heatmaps generated!")
        else:
            print(f"GRAD-CAM STATUS: PARTIAL - Only {heatmaps_generated}/{successful} heatmaps generated")
        
        if total > 0:
            if accuracy >= 80:
                print(f"ACCURACY STATUS: EXCELLENT - {accuracy:.1f}% matches expected results")
            elif accuracy >= 60:
                print(f"ACCURACY STATUS: MODERATE - {accuracy:.1f}% matches expected results")
            else:
                print(f"ACCURACY STATUS: LOW - {accuracy:.1f}% matches expected results")
                print("NOTE: Low accuracy may be due to limited training data or class imbalance")
        
        return True
    else:
        print(f"MODEL STATUS: HAS ISSUES - {errors} errors out of {len(test_images)} tests")
        return False

if __name__ == "__main__":
    success = validate_model()
    sys.exit(0 if success else 1)
