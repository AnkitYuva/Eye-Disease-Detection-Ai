import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from model import predict

# Test with a dummy path (will use mock if model not loaded properly)
print("Testing prediction...")
result = predict("test.jpg")
print(f"Prediction result: {result}")
print(f"Keys: {result.keys()}")
